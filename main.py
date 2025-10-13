import os
import sys

import streamlit as st

from backend.vectorstore import build_store
from backend.mmrag import answer_query
import base64

#add current working dir to sys path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

#set page config
st.set_page_config(page_title='Documind',
                   layout='wide',initial_sidebar_state='expanded')



#---- Sidebar ---
st.sidebar.title('File Upload')

#select file but not upload
uploaded_file = st.sidebar.file_uploader(
    label = 'Upload you PDF file',
    type=['pdf'],
    help='Upload your document here',
    key = 'file_uploader'
)

#Button to trigger uplaod
if uploaded_file is not None:
    if st.sidebar.button('Upload File'):
        st.sidebar.success(body = f'{uploaded_file.name} uploaded successfully')
        st.session_state['uploaded_file'] = uploaded_file
        st.session_state['file_uploaded'] = True   # 👈 flag

        #add progress bar
        progress_bar_text = st.empty()
        progress_bar_main = st.progress(0)

        #preprocess and save the retriver
        st.session_state['retriever'] = build_store(
            uploaded_file,
            progress_bar_main,
            progress_bar_text
        )

# reset button
if st.sidebar.button("Reset / Clear PDF"):
    st.session_state.pop("uploaded_file", None)
    st.session_state.pop("retriever", None)
    st.sidebar.success("PDF cleared. Upload a new file to continue.")

#----- Main Page ----
st.title('Documind')
st.markdown('This multimodal app allows you to talk to any pdf file having text,images,tables,formulas etc')
st.markdown('To get started, upload your file from the sidebar')



if "uploaded_file" not in st.session_state:
    st.info("Upload a file from the sidebar to get started.")
else:
    file = st.session_state["uploaded_file"]
    st.success(f"Using file: {file.name}")

    if "retriever" in st.session_state:
        query = st.text_input("Enter your query here")
        if query:
            response_dict = answer_query(st.session_state["retriever"], query)
            st.success("Response:")
            st.text(response_dict["response"])
            
            print('Response Dict : \n', response_dict)
            #Display the context
            st.subheader(body = 'Context Based on which above response was generated' )
            
            for text in response_dict['context']['texts']:
                st.text(text.text)
                st.text(body = f"Page number: {text.metadata.page_number}")

            if response_dict['context']['images']:
                for image in response_dict['context']['images']:
                    image_data = base64.b64decode(image.metadata.image_base64)
                    # Display the image

                    st.image(image = image_data, use_container_width=True)
                            

