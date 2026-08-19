from hashlib import sha256
import hashlib
import logging
#from information_retrieval2 import BgeEmbedding
from langchain_core import documents
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path
import asyncio
import chromadb
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document


logger = logging.getLogger("localRAG")
logger.setLevel(logging.INFO)

class LocalRAG:
    def __init__(self,embedding, persist_directory="./chroma_db", collection_name="local_documents"):
        self.embedding = embedding
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        self.client = chromadb.PersistentClient(self.persist_directory)
        self.collection = self.client.get_or_create_collection(self.collection_name)


    def load_documents(self,document_directory:str):
        print("调用load方法")
        documents = []
        for path in Path(document_directory).rglob("*"):
            if not path.is_file():
                print("_____")
                continue
            suffix = path.suffix.lower()
            try:
                if suffix == ".doc":
                    loader = Docx2txtLoader(str(path))
                elif suffix == ".pdf":
                    loader = PyPDFLoader(str(path))
                elif suffix == ".md" or suffix == ".txt":
                    loader = TextLoader(str(path),encoding="utf-8",autodetect_encoding=True)
                else:
                    continue
                print("开始——————")
                loader_documents=loader.load()
                for document in documents:
                    document.matedata['source']=str(path.resolve())
                    document.metedata['file_name']=path.name
                documents.extend(loader_documents)
                print("结束————————")
            except Exception as e:
                logger.error(e)
                logger.exception("加载本地文档失败：%s", path)
        return documents

    @staticmethod
    def build_chunk_id( document, chunk_index:int):
        source = str(document.metadata.get("source",""))
        page = str(document.metadata.get("page",""))

        raw_id = (
            f"{source}|{page}|{chunk_index}|"
            f"{document.page_content}"
        )
        return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()

    @staticmethod
    def safe_metadata(metadata):
        results1 = {}
        type1=(int,float,bool,str)
        for key, value in metadata.items():
            if value is None:
                continue
            if isinstance(value, type1):
                results1[str(key)] = value
            else:
                results1[str(key)] = str(value)
        return results1

    def build_index(self,documents:Document, batch_size:int=64):
        #判断document是否有内容
        if not documents:
            raise ValueError(
                f"目录中没有可处理的文档"
            )
        #有，进行切块
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=120,
            separators=[
                "\n\n",
                "\n",
                "。",
                "！",
                "？",
                "；",
                " ",
                "",
            ]
        )
        chunks = splitter.split_documents(documents)
        #遍历块，对metadata添加字段chunk_index、retrieval_type
        for index,chunk in enumerate(chunks):
            chunk.metadata['chunk_index']=index
            chunk.metadata['retrieval_type']="local_rag"
        #分批遍历块拿到page_content进行向量化，生成ids和对metadata字段进行处理
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]

            texts = [document.page_content for document in batch]
            vectors = self.embedding.embed_documents(texts)
            ids = [self.build_chunk_id(document,i+index) for index, document in enumerate(batch)]
            metadatas = [self.safe_metadata(document.metadata) for document in batch]
        #更新记录
        self.collection.upsert(ids=ids,documents=texts,embeddings=vectors,metadatas=metadatas)

        logger.info("写入Chroma：%s/%s", min(i + batch_size,
                                            len(chunks)), len(chunks),
                    )
        logger.info(
            "Chroma索引构建完成，documents=%s chunks=%s",
            len(documents),
            len(chunks),
        )
        return len(chunks)

    def search_sync(self,query:str, top_k:int):
        query = query.strip()

        if not query:
            return []
        #查询向量库是否有数据
        count = self.collection.count()
        if count==0:
            return []

        #对query进行向量化
        query_vectors = self.embedding.embed_query(query)
        #到向量库查询结果
        results_vt = self.collection.query(
            query_vectors,
            n_results=min(top_k,count),
            include = [
                "metadatas",
                "documents",
                "distances",
            ]
        )
        #对结果进行重新封装成Document
        retrieval_results = []
        metadatas = results_vt.get("metadatas",[[]])
        documents = results_vt.get("documents", [[]])
        distances = results_vt.get("distances", [[]])
        for document,metadata,distance in zip(documents[0],metadatas[0],distances[0]):
            metadata=dict(metadata or {})
            metadata['retrieval_type']="local_rag"
            metadata['distance']=float(distance)

            retrieval_results.append(Document(metadata=metadata,page_content=document))

        return retrieval_results

    async def search(self,query: str, top_k: int = 5,):
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(
                    self.search_sync,
                    query,
                    top_k,
                ),
                timeout=15,
            )
        except Exception as e:
            logger.exception("Chroma本地文档检索异常，query=%s", query)
            logger.exception(e)
            return []

    def count(self) -> int:
        return self.collection.count()


def build_chroma():
    # embedding = BgeEmbedding()
    #
    # local_rag = LocalRAG(embedding,persist_directory="./chroma_db", collection_name="product_documents")
    #
    # docs=local_rag.load_documents(document_directory="./data")
    # chunk_count = local_rag.build_index(docs)
    #print("本地文档块数量：", chunk_count)
    print("")

# async def test_local_rag():
#     embedding = BgeEmbedding()
#     local_rag = LocalRAG(
#         embedding=embedding,
#         persist_directory="./chroma_db",
#         collection_name="product_documents",
#     )
#     documents = await local_rag.search(
#         "iPhone如何迁移旧手机数据？",
#         top_k=5,
#     )
#     for document in documents:
#         print("来源：", document.metadata.get("source"))
#         print("页码：", document.metadata.get("page"))
#         print("距离：", document.metadata.get("distance"))
#         print("内容：", document.page_content)
#         print("-" * 80)
#
#
# if __name__ == "__main__":
#
#      #build_chroma()
#     asyncio.run(test_local_rag())