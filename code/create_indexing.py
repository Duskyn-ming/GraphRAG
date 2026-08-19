import logging
import re
import jieba
from sentence_transformers import SentenceTransformer
from neo4j_graphrag.indexes import create_vector_index,create_fulltext_index,upsert_vectors
from neo4j import GraphDatabase

embed_model = SentenceTransformer("./model/bge-base-zh-v1.5")
vector_dim = 768
embed_batch_size = 64

#日志处理
logger = logging.getLogger("indexing")
logger.setLevel(logging.INFO)
if not logger.handlers:
    formatter = logging.Formatter('%(levelname)s-%(asctime)s-%(name)s: %(message)s')
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logger.addHandler(handler)

#删除所有约束
def drop_constraint(driver):
    """删除所有约束"""
    records = driver.execute_query("SHOW CONSTRAINTS").records
    for record in records:
        driver.execute_query(f"DROP CONSTRAINT {record['name']} if exists")


#删除所有没有约束的索引
def drop_index(driver):
    """删除所有没有约束的索引"""
    records = driver.execute_query("SHOW INDEX").records
    for record in records:
        if record['owningConstraint'] is None:
            driver.execute_query(f"DROP INDEX {record['name']} if exists")

#创建向量索引
def create_my_vector_index(driver, label, propety="name"):
    """#创建向量索引"""
    create_vector_index(
        driver,
        name=f"{label.lower()}_vector",
        label=label,
        embedding_property="embedding",
        dimensions=vector_dim,
        similarity_fn="cosine"
    )
    records_list = driver.execute_query(f"MATCH (n:{label}) WHERE n.embedding IS NULL RETURN elementId(n) as id,n.{propety} as text").records
    if not records_list:
        logger.info(f"所有{label}已经嵌入向量")
        return

    ids=[]
    texts=[]
    for record in records_list:
        ids.append(record['id'])
        texts.append(record['text'])

    logger.info(f"计算 {label} ({len(records_list)}) 的嵌入向量")
    embeddings=embed_model.encode(texts,batch_size=embed_batch_size,normalize_embeddings=True)

    logger.info(f"写入 {label} ({len(records_list)}) 的嵌入向量")
    upsert_vectors(driver, ids=ids, embeddings=embeddings,embedding_property="embedding")

#创建全局索引
def create_fulltext_my_index(driver, label, propety):
    """ 创建全局索引"""
    create_fulltext_index(
        driver,
        name=f"{label.lower()}_fulltext",
        label=label,
        node_properties=["fulltext"]
    )


    records_list = driver.execute_query(f"MATCH (n:{label}) WHERE n.fulltext IS NULL RETURN elementId(n) as id,n.{propety} as text").records
    if not records_list:
        logger.info(f"{label} 所有节点皆存在全文索引属性")
        return
    logger.info(f"计算 {label} ({len(records_list)}) 的全文索引")
    ids = []
    fulltexts = []
    pattern = re.compile(r"[a-zA-Z0-9\u4e00-\u9fa5]+")
    for record in records_list:
        ids.append(record['id'])
        for word in jieba.lcut(record['text']):
            if pattern.fullmatch(word):
                fulltexts.append(' '.join(word.strip()))

    # 按 elementId 添加全文索引属性
    logger.info(f"写入 {label} ({len(fulltexts)}) 的全文索引")
    insert_batch_size = 1000
    for i in range(0, len(fulltexts), insert_batch_size):
        batch_rows = [
            {"id":id_,"fulltext":fulltext}  for id_,fulltext in zip(ids[i:i+insert_batch_size], fulltexts[i:i+insert_batch_size])
        ]

        driver.execute_query("UNWIND $rows AS row MATCH (n) WHERE elementId(n)=row.id SET n.fulltext=row.fulltext",{"rows":batch_rows})

if __name__ == '__main__':
    neo4j_url="neo4j://localhost"
    neo4j_auth=("neo4j", "Z@mypassword01")
    with GraphDatabase.driver(uri=neo4j_url, auth=neo4j_auth) as driver:
        logger.info("索引构建开始...")
        # 1.清空约束和索引
        drop_constraint(driver)
        drop_index(driver)
        logger.info("清空约束和索引完成")

        # 2.创建向量索引
        # 清空所有的向量值
        driver.execute_query("MATCH (n) REMOVE n.embedding")
        create_my_vector_index(driver, "Category3", "category3_name")
        create_my_vector_index(driver, "Category2", "category2_name")
        create_my_vector_index(driver, "Category1", "category1_name")
        create_my_vector_index(driver, "Trademark", "trademark_name")
        create_my_vector_index(driver, "SPU", "spu_name")
        create_my_vector_index(driver, "SKU", "sku_name")
        create_my_vector_index(driver, "Attr", "attr_value")

        # # 3.创建全文索引-倒排索引
        driver.execute_query("MATCH (n) REMOVE n.fulltext")
        create_fulltext_my_index(driver, "Category3", "category3_name")
        create_fulltext_my_index(driver, "Category2", "category2_name")
        create_fulltext_my_index(driver, "Category1", "category1_name")
        create_fulltext_my_index(driver, "Trademark", "trademark_name")
        create_fulltext_my_index(driver, "SPU", "spu_name")
        create_fulltext_my_index(driver, "SKU", "sku_name")
        create_fulltext_my_index(driver, "Attr", "attr_value")