from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda,RunnablePassthrough,RunnableMap
from langchain_core.messages import HumanMessage

import os
from dotenv import load_dotenv

base_dir = os.path.abspath(os.path.join(os.path.abspath(__file__), "..",'..'))

# Construct the .env path
ENV_PATH = os.path.join(base_dir, ".env")
load_dotenv(ENV_PATH)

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