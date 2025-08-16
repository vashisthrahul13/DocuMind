from langchain_openai import OpenAIEmbeddings,ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda,RunnablePassthrough,RunnableParallel, RunnableMap
from langchain_community.vectorstores import Chroma
from langchain.storage import InMemoryStore
from langchain.schema import Document
from langchain.retrievers.multi_vector import MultiVectorRetriever
from langchain_core.messages import HumanMessage

from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title

import uuid


#load env variables
from dotenv import load_dotenv

load_dotenv('.env')



#seperate text, table and image
def seperate_data(file):

	#reading and chunking the pdf -> Parses a pdf document into a list of interpreted elements
	chunks = partition_pdf(
		file=file,
		infer_table_structure=True,            # extract tables
		strategy="hi_res", # mandatory to infer tables
		extract_image_block_types=["Image"],
		extract_image_block_to_payload=True,   # if true, will extract base64 for API usage
	)

	tables = []
	texts =[]
	images = []

	#seperate images,tables and text
	for chunk in chunks:
		if 'Image' in str(type(chunk)):
			images.append(chunk)
		elif 'Table' in str(type(chunk)):
			tables.append(chunk)
		else:
			texts.append(chunk)

	#chunking texts based on title
	text_chunks = chunk_by_title(elements=texts,
								max_characters=1000,
									combine_text_under_n_chars=250,
									multipage_sections=True)
	
	return  images,tables,text_chunks


#summarize tables
def summarize_tables(tables):

	table_summarization_prompt = PromptTemplate(
		template = """
	You are an assistant that summarizes table information for creating embeddings in a vector database.
	Produce a concise yet detail-rich summary so that embeddings capture key information.
	Respond only with the summary — no extra commentary or introductory phrases.

	The table is in html format.

	Table: {element}

	""",
	input_variables=['element']
	)

	#embedding model
	summarize_model = ChatOpenAI(model='gpt-4.1-mini-2025-04-14')

	#output parser
	parser = StrOutputParser()

	#building chain
	table_summary_chain = RunnableLambda(lambda table : {'element':table.metadata.text_as_html}) |table_summarization_prompt | summarize_model | parser

	#invoking chain for texts
	table_summaries = table_summary_chain.batch(tables,{'max_concurrency':3})	#to parallel process multiple items -> improves speed

	return table_summaries

#summarizing images
def summarize_images(images):
	prompt_template ="""
	You are an assistant describing an image for creating embeddings in a vector database.  
	Provide a concise, detail-rich description to capture key information for embeddings.  
	Describe the image thoroughly
	Include specific details about any graphs, such as bar plots, without adding commentary or introductory phrases."""

	messages = [
		('user',[
			{'type':'text','text':prompt_template},
			{'type':'image_url','image_url':{"url": "data:image/jpeg;base64,{image}"}}
		])
	]

	prompt = ChatPromptTemplate.from_messages(messages)

	#embedding model
	summarize_model = ChatOpenAI(model='gpt-4.1-mini-2025-04-14')

	#output parser
	parser = StrOutputParser()

	image_summary_chain = RunnableLambda(lambda image:{'image':image.metadata.image_base64}) | prompt | summarize_model| parser

	image_summaries = image_summary_chain.batch(images)
	
	return image_summaries


def build_vectorstore():

	#delete vector store if already exists
	try:
		Chroma(
			collection_name="multimodal_rag",
			embedding_function=embedding_model,
			persist_directory=None
		).delete_collection()
	except Exception:
		pass  # Ignore if collection doesn't exist

	#define embedding model
	embedding_model = OpenAIEmbeddings()

	#define vectorstore
	vectorstore = Chroma(collection_name='multimodal_rag',
						embedding_function=embedding_model,
							persist_directory=None  # in-memory only 
							)

	#storage layer for parent document
	store = InMemoryStore()
	id_key = 'doc_id'

	#define the retriever
	retriever = MultiVectorRetriever(
		vectorstore = vectorstore,
		docstore = store,
		id_key = id_key
	)

	#adding id keys seperately
	retriever.id_key = id_key
	return retriever

def add_docs(retriever,docs):
	
		# Generate unique IDs for each text chunk
	doc_ids = [str(uuid.uuid4()) for _ in docs['text_chunks']]

	# Create raw text Documents (skip empty chunks)
	raw_text_docs = [
		Document(page_content=text.text, metadata={retriever.id_key: doc_id, "type": "text"})
		for text, doc_id in zip(docs['text_chunks'], doc_ids)
		if text.text and text.text.strip()   # ✅ filter out empty text
	]

	# Add raw text docs
	if raw_text_docs:
		retriever.vectorstore.add_documents(raw_text_docs)
		retriever.docstore.mset(list(zip(doc_ids, docs['text_chunks'])))
		print(f"✅ Added {len(raw_text_docs)} raw texts to vector store.")
	else:
		print("⚠️ No valid raw texts to add.")


	# Add tables
	table_ids = [str(uuid.uuid4()) for _ in docs['tables']]
	summary_tables = [
		Document(page_content=summary, metadata={retriever.id_key: table_ids[i], "type": "table"})
		for i, summary in enumerate(docs['table_summaries'])
		if summary and summary.strip()   # ✅ filter out empty summaries
	]

	if summary_tables:
		retriever.vectorstore.add_documents(summary_tables)
		retriever.docstore.mset(list(zip(table_ids, docs['tables'])))
		print(f"✅ Added {len(summary_tables)} summary tables to vector store.")
	else:
		print("⚠️ No valid tables to add.")


	# Add image summaries
	img_ids = [str(uuid.uuid4()) for _ in docs['images']]
	summary_img = [
		Document(page_content=summary, metadata={retriever.id_key: img_ids[i], "type": "image"})
		for i, summary in enumerate(docs['image_summaries'])
		if summary and summary.strip()   # ✅ filter out empty image summaries
	]

	if summary_img:
		retriever.vectorstore.add_documents(summary_img)
		retriever.docstore.mset(list(zip(img_ids, docs['images'])))
		print(f"✅ Added {len(summary_img)} summary images to vector store.")
	else:
		print("⚠️ No valid image summaries to add.")



def preprocess_file(file, progress_bar_main = None, progress_bar_text = None):

	#code for progress bar
	steps = [
        "Extracting text, images, tables...",
        "Summarizing tables...",
        "Summarizing images...",
        "Building vector store...",
        "Adding documents..."
    ]

	def update_progress(step_num):
		progress = int((step_num / len(steps)) * 100)
		message = steps[step_num - 1]

        # update main page progress
		if progress_bar_main and progress_bar_text:
			progress_bar_main.progress(progress)
			progress_bar_text.text(message)


	# ---- Step 1: extract ----
	update_progress(1)
	images,tables,text_chunks = seperate_data(file)

	# ---- Step 2: summarize tables ----
	update_progress(2)
	table_summaries = summarize_tables(tables)

	# ---- Step 3: summarize images ----
	update_progress(3)
	image_summaries = summarize_images(images)

	# ---- Step 4: build vector store ----
	update_progress(4)
	retriever = build_vectorstore()

	# ---- Step 5: add docs ----
	update_progress(5)
	all_docs = {'text_chunks':text_chunks, 
			 'images':images,
			 'image_summaries':image_summaries,
			 'tables':tables,
			 'table_summaries':table_summaries}
	
	add_docs(retriever=retriever,docs=all_docs)

	# ✅ final step
	if progress_bar_main:
		progress_bar_main.progress(100)
		progress_bar_text.text("✅ File processed successfully!")

	return retriever


def parse_retrieved_docs(docs):
	images = []
	tables = []
	texts = []

	for doc in docs:

		if doc.to_dict()['type'] =='Image':
			images.append(doc)

		elif doc.to_dict()['type'] == 'Table':
			tables.append(doc)

		else:
			texts.append(doc)
		
		return {'images':images,'tables':tables,'texts':texts}


def build_prompt(kwargs):

	docs_by_type = kwargs['context']
	question = kwargs['question']
	prompt_content = []

		#add text to context
	context_text = ""
	for doc in docs_by_type['texts']:
		context_text = '\n'.join(doc.text)

	prompt_template = f"""
			Answer the question based only on the following context, which can include text, tables, and the below image.
			Context: {context_text}
			Question: {question}
			"""
	
	prompt_content.append({'type':'text','text':prompt_template})

	#add images to context
	for image in docs_by_type['images']:
		prompt_content.append(
			{'type':'iamge_url',
				'image_url':{"url": f"data:image/jpeg;base64,{image.metadata.image_base64}"}}
		)

	prompt = ChatPromptTemplate.from_messages(
		[HumanMessage(content=prompt_template)]
	)

	return prompt

	

#fetching response
def answer_query(retriever, query):

	parser = StrOutputParser()

	model = ChatOpenAI(model='gpt-4.1-mini-2025-04-14')

	retrieval_chain = RunnableMap({
		'context' : retriever | RunnableLambda(parse_retrieved_docs),
		'question' : RunnablePassthrough()
	})

	response_chain = RunnableLambda(build_prompt) | model | parser

	main_chain = retrieval_chain | RunnableMap({
		'context' : RunnableLambda(lambda x: x['context']),
		'question' : RunnableLambda(lambda x: x['question']),
		'response' : response_chain
	})
	#explaination : Retrieval chain returns and dict with context and question -> Then using runnable map and Runnable Lambda context and question is extracted from the dict returned by retrieval chain -> response is extracted by response chain

	result = main_chain.invoke(query)

	return result