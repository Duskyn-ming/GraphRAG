import os
import re
from Local_RAG import LocalRAG
import dotenv
import jieba
import logging
import asyncio
from typing import Any, Text
from neo4j import GraphDatabase
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from neo4j.exceptions import CypherSyntaxError
from neo4j_graphrag.retrievers import HybridRetriever
from langchain_openai.chat_models import ChatOpenAI
from langchain_community.graphs.neo4j_graph import Neo4jGraph
from neo4j_graphrag.retrievers.text2cypher import extract_cypher
from langchain_community.chains.graph_qa.cypher import CypherQueryCorrector, \
    Schema  # type: ignore # ignore: type-checking
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

import logging

# 配置控制台日志
logger = logging.getLogger("retrieval")
logger.setLevel(logging.INFO)
if not logger.handlers:
    formatter = logging.Formatter("[%(levelname)s]%(asctime)s: %(message)s")
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logger.addHandler(handler)

"""
1. 根据用户的问题，确定入口节点的类型和实体： “推荐苹果手机” -》 Trademark, 苹果
2. 根据入口节点的类型和实体，使用混合检索获取入口节点     {“Trademark”: 苹果}
3. 生成Cypher语句
4. 验证Cypher语句：语法、逻辑是否符合要求，列出错误详细
5. 校正Cypher语句
6. 执行Cypher语句
"""


# 路由输出定义,使用Pydantic定义数据模型
class RouteItem(BaseModel):
    label: str = Field(..., description='节点类型，比如"SKU"')  # 节点类型，如 "SKU"、"Trademark"
    entity: str = Field(..., description="实体文本")  # 实体文本，如 "华为Mate 40"


class RouteOutput(BaseModel):
    need_graph_search: bool = Field(
        description="是否需要查询Neo4j知识图谱"
    )
    need_local_search: bool = Field(
        description="是否需要查询本地文档"
    )
    standalone_query: str = Field(
        default="",
        description="结合历史对话改写后的独立问题",
    )
    outputs: list[RouteItem] = Field(
        default_factory=list,
        description="知识图谱入口节点",
    )
    answer: str | None = Field(
        default=None,
        description="不需要检索时的直接回答",
    )

def get_chat_history(chat_events: list[dict[str, Any]] | None, max_messages: int = 6) -> str:
    """将最近的历史对话格式化为文本。"""
    if not chat_events:
        return ""

    normalized_events: list[tuple[str, str]] = []

    for event in chat_events:
        if not isinstance(event, dict):
            continue
        role = str(event.get("role") or "").strip().lower()
        content = str(event.get("content") or "").strip()
        normalized_events.append((role, content))

    # 使用偶数条消息，尽量保留完整问答轮次
    max_messages = max(2, max_messages)
    if max_messages % 2 != 0:
        max_messages += 1

    recent_events = normalized_events[-max_messages:]

    return "\n".join(
        f"{role}: {content}"
        for role, content in recent_events
    )


class BgeEmbedding(Embeddings):
    """定义嵌入模型"""

    def __init__(self):
        # 将相对路径转为绝对路径，避免被当作 HuggingFace repo id
        model_path = "./model/bge-base-zh-v1.5"
        self.model = SentenceTransformer(model_path)

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(
            texts, batch_size=64, normalize_embeddings=True
        )
        return [list(map(float, emb)) for emb in embeddings]


class GraphRAG:
    """GraphRAG 知识图谱检索类"""

    def __init__( self,embeddings,local_rag: LocalRAG | None = None ,):

        self.embeddings = embeddings
        self.local_rag = local_rag
        self.driver = None
        self.neo4j_schema = None
        self.cypher_corrector = None
        self.llm = None

        # 入口节点可选标签
        self.optional_label = (
            '- Category1:   一级分类，如"食品饮料"、"家用电器"、"手机"'
            '- Category2:   二级分类，如"大家电"、"香水彩妆"'
            '- Category3:   三级分类，如"手机"、"香水"、"笔记本"'
            '- Trademark:   品牌，如"华为"、"索芙特"、"金沙河"'
            '- SPU:         商品名称，如"华为Mate 40 pro"'
            '- SKU:         单品名称，如"联想（Lenovo） 拯救者Y9000P 2022 16英寸游戏笔记本电脑 i9-12900H RTX3070Ti 钛晶灰"'
            '- Attr:        商品属性值，如"70英寸"、"蓝色"、"非有机食品"'
            '- User:        用户ID，如"176"'
        )

        # Text2SQL
        # 准备4个提示词： 1.标签识别   2.生成Cypher   3.Cypher校验   4.Cypher校正
        # 1. 路由标签识别
        # 1. 路由标签识别
        self.route_label_prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(
                """
                    你是商品知识图谱系统的多轮对话路由助手。
                    你必须始终使用唯一的 RouteOutput 结构返回结果。
                    不要把任何字段值当作工具名称。
                    
                    在回答用户问题时，请判断需要使用哪些数据源。
                    1. 商品知识图谱
                    商品属性、品牌、分类、SKU、SPU、用户行为和实体关系等问题：- need_graph_search=true- need_local_search=false
                    2. 本地文档
                    商品说明书、使用方法、售后政策、操作步骤、故障处理等问题：- need_graph_search=false- need_local_search=true
                    3. 混合检索
                    同时需要商品事实和说明文档，例如：
                    “iPhone 12的内存是多少，如何迁移旧手机数据？”
                    返回：- need_graph_search=true- need_local_search=true
                    4. 普通对话
                    问候、写诗、询问聊天历史等无需检索的问题：- need_graph_search=false- need_local_search=false- answer直接回答
                    无论属于哪种情况，都必须使用RouteOutput返回结果，
                    不能把字段名称或字段值作为工具名称。
                    

                    处理规则：
                    1. 商品知识图谱问题
                    如果问题涉及商品、SKU、SPU、品牌、分类、属性或用户行为关系：
                    - need_graph_search 返回 true
                    - standalone_query 返回结合历史改写后的独立问题
                    - outputs 返回图谱检索入口节点
                    - answer 返回 null

                    2. 不需要知识图谱的问题
                    例如：
                    - 写一首诗
                    - 普通问候
                    - 闲聊
                    - 询问前面的聊天内容

                    处理要求：
                    - need_graph_search 返回 false
                    - outputs 返回空列表
                    - 根据问题直接生成 answer
                    - standalone_query 可以返回用户当前问题

                    3. 多轮指代
                    如果当前问题包含“它、这个、那款”等指代，
                    请根据历史对话将其改写成完整的 standalone_query。

                    可选知识图谱节点：
                    {optional_label}

                    再次强调：
                    无论问题属于哪种情况，都必须返回 RouteOutput
                """),
            HumanMessagePromptTemplate.from_template(
                """
                历史对话：
                {chat_history}

                用户当前问题：
                {query}
                """
            )]
        )
        # Cypher 生成 prompt
        # 2. Cypher 生成
        self.relationship_rules = """
            (:User)-[:View]->(:SKU)
            (:SKU)-[:Belong]->(:SPU)
            (:SKU)-[:Have]->(:Attr)
            (:SPU)-[:Belong]->(:Trademark)
            (:SPU)-[:Belong]->(:Category3)
            (:Category3)-[:Belong]->(:Category2)
            (:Category2)-[:Belong]->(:Category1)

            必须遵守：
            1. Attr只能通过(:SKU)-[:Have]->(:Attr)查询。
            2. 禁止生成：(:SPU)-[:Have]->(:Attr)
            3. SKU 同时连接SPU和Attr时，这是分支结构，必须拆成多个Match:
                Match (sku:SKU)-[:Belong]->(spu:SPU)
                Match (sku:SKU)-[:Have]->(attr:Attr)
            4. 禁止错误的写成：
                Match (sku:SKU)-[:Belong]->(spu:SPU)-[:Have]->(attr:Attr)
            5. 只有用户行为和个性化问题才使用User节点。
            6. 商品参数等事实查询不使用 User 节点
        """
        self.generate_cypher_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    """你是一个Cypher专家，请根据入口节点、用户问题和Schema,生成准确的 Cypher 查询语句，
                    {relationship_rules}

                    要求：
                    1.每个关系的起始标签、关系类型、结束标签，必须按照Schema中的定义填写。
                    2.查询结果必须直接回答用户问题。
                    3.不要返回 embedding 等无法属性。
                    4.只返回Cypher语句，不要输出解释或者Markdown代码块。

                    完整的Schema
                    {schema}

                    """
                ),
                HumanMessagePromptTemplate.from_template(
                    "入口节点:\n{entry_nodes}\n\n用户输入:\n{query}\n\nCypher语句:"
                ),
            ]
        )
        # Cypher 验证 prompt
        # 3. Cypher 验证
        self.validate_cypher_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    "你是一位Cypher专家，正在审查一位初级开发人员编写的Cypher语句。你需要根据schema和用户输入，检查如下内容：\n"
                    "* Cypher语句中是否需要包含用户信息作为过滤条件？\n"
                    "* Cypher语句中是否有任何语法错误？\n"
                    "* Cypher语句中的关系方向是否符合schema中的定义？\n"
                    "* Cypher语句中是否漏定义了变量或使用了未定义的变量？\n"
                    "* Cypher语句检索出的内容能否用于回答用户的问题？\n"
                    '以严格列表格式输出错误信息，比如"["错误1", "错误2"]"，始终解释schema与Cypher语句之间的差异。'
                    "如果确认没有问题，返回空内容即可。\n"
                    "schema:\n{schema}"
                ),
                HumanMessagePromptTemplate.from_template(
                    "入口节点:\n{entry_nodes}\n\n"
                    "用户输入:\n{query}\n\n"
                    "待验证的Cypher语句:\n{cypher}"
                ),
            ]
        )
        # Cypher 校正 prompt
        # 4. Cypher 校正
        self.correct_cypher_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    """
                        你是一位Cypher专家，请根据Schema和错误信息，对Cypher语句进行修正。
                        重新生成一个完整且合法的Cypher语句。

                        {relationship_rules}
"
                       注意：
                       1. 不只是修改箭头方向，还要检查关系两端的节点标签。
                       2. 如果原查询把分支错误的写成线性路径，必须拆成多个Match。
                       3. 只输出最终 Cypher语句，不要输出解释或者Markdown代码块。

                       完整 Schema:
                        {schema}
                        """

                ),
                HumanMessagePromptTemplate.from_template(
                    "入口节点:\n{entry_nodes}\n\n"
                    "用户输入:\n{query}\n\n"
                    "错误信息:\n{errors}\n\n"
                    "待更正的Cypher语句:\n{cypher}\n\n"
                    "重新生成的Cypher语句:"
                ),
            ]
        )

    def connect(self, neo4j_url: str, neo4j_auth: tuple[str, str]) -> None:
        dotenv.load_dotenv()
        # api_key = os.getenv("DASHSCOPE_API_KEY")
        # base_url = os.getenv("DASHSCOPE_BASE_URL")
        self.driver = GraphDatabase.driver(neo4j_url, auth=neo4j_auth)
        neo4j_graph = Neo4jGraph(
            neo4j_url,
            neo4j_auth[0],
            neo4j_auth[1],
            enhanced_schema=True
        )
        self.neo4j_schema = neo4j_graph.schema

        corrector_schema = [
            Schema(el["start"], el["type"], el["end"])
            for el in neo4j_graph.structured_schema.get("relationships")  # # type: ignore
        ]

        # 3、初始化 Cypher查询校正器（langchain提供的api）
        self.cypher_corrector = CypherQueryCorrector(corrector_schema)

        # model_name = "qwen3.8-max"
        model_name = "gpt-4o"

        self.llm = ChatOpenAI(
            model=model_name,
            # base_url=base_url,
            # api_key=api_key
        )

    async def route_label(self, query, chat_history: str = "") -> RouteOutput:
        """根据用户的问题以及历史记录，确定标签的类型及实体"""
        query = query.strip()
        if not query:
            return RouteOutput(
                outputs=[],
                need_graph_search=False,
                answer="请输入要咨询的问题！",
                standalone_query=""
            )

        # "请帮我推荐一款苹果手机" -》LLM-》 {"Trademark": "苹果", "Category3": "手机"}
        route_prompt = self.route_label_prompt.format_prompt(
            query=query,
            chat_history=chat_history,
            optional_label=self.optional_label
        )
        route_result = await self.llm.with_structured_output(RouteOutput).ainvoke(route_prompt)
        if not isinstance(route_result, RouteOutput):
            raise TypeError(f"路由返回类型错误，期望 RouteOutput，实际 {type(route_result)}")

        logger.info(f"1. 路由结果：{route_result}")
        return route_result

    async def node_retrieval(self, route_res, top_k):
        """
        根据路由结果，获取具体的节点
        路由结果为：[RouteItem(label='Category3', entity='手机'),RouteItem(label="User", entity="12"), RouteItem(label='Trademark', entity='苹果')]
        1. 判断节点类型是否为用户节点，如果是则直接查询
        2. 否则，其他类型的节点进行混合检索
            向量检索
            全文检索
        3. 返回结果
           {
               "Category3":[
                   {"Category3_name": "手机1", score: 0.9},
                   {"Category3_name": "手机2", score: 0.8}
               ],
               "Trademark":[
                   {"Trademark_name": "苹果", score: 0.9},
                   {"Trademark_name": "红苹果", score: 0.8},
                   {"Trademark_name": "Apple", score: 0.5}
               ],
               "SKU": [
                   {"SKU_name": "小米", score: 0.9},
                   {"SKU_name": "小米 plus", score: 0.8}
               ],
               "User":[

               ]
               ...
           }

        """

        # 1. 判断节点类型
        paris = []  # (label, entity)需要混合检索的节点
        retrieved_nodes = {}  # 返回检索到的所有节点
        for i in route_res:
            if not i.entity:
                continue
            if i.label == "User":  # 用户节点,则直接查询
                # 用户节点，精确查询
                user_node = self.driver.execute_query(
                    "match (n:User) where n.user_id = $user_id return n",
                    parameters_={"user_id": int(i.entity)},
                ).records

                # 注意：用户节点在当前案例中没有啥实际用处，所以这里不做任何其他处理。。。
                retrieved_nodes.setdefault(i.label, []).append(user_node)
            else:
                # 其他类型的节点，进行混合检索
                paris.append((i.label, i.entity))  # [(Category3, "手机"),(Trademark, "苹果华为"),(SPU, "xxxxxxxxx")....]

        if not paris:
            return retrieved_nodes

        # 2. 混合检索
        labels, entities = zip(*paris)
        labels, entities = list(labels), list(entities)  # 转换成list

        # 需要对entiteis中的内容进行分词 苹果华为-> "苹果 or 华为"

        # 拆出来后主要为后面进行全文检索
        query_texts = [
            " OR ".join(
                [
                    word.strip() for word in jieba.lcut(entity) if
                    re.fullmatch(r"[a-zA-Z0-9\u4e00-\u9fa5]+", word.strip())  # 过滤掉不符合正则表达式的词汇
                ]
            )
            for entity in entities
        ]

        # 相似的检索就需要向量化
        query_vectors = self.embeddings.embed_documents(entities)
        results = []  # 存储检索的结果

        tasks = []  # 异步任务池

        # 同步进行混合检索
        for label, query_text, query_vector in zip(labels, query_texts, query_vectors):
            # 构建检索器
            retriever = HybridRetriever(
                self.driver,
                vector_index_name=label.lower() + "_vector",
                fulltext_index_name=label.lower() + "_fulltext",
            )

            # 进行混合检索
            # result = retriever.get_search_results(
            #     query_text,
            #     query_vector,
            #     top_k,
            #     effective_search_ratio=2 # 混合搜索的权重
            # )
            # results.append(result)
            tasks.append(
                asyncio.to_thread(
                    retriever.get_search_results,
                    query_text,
                    query_vector,
                    top_k,
                    effective_search_ratio=2
                )
            )

        # 将同步执行变成异步进行混合检索，并发执行
        results = await asyncio.gather(*tasks)

        # 3. 转换成需要的数据结构
        # 遍历每一对标签和对应的检索结果，根据标签类型构建结果格式，提取节点名称/值和得分，添加到retrieved_nodes中
        # 对于Attr标签，使用{标签名}_value作为key，而其他的{标签名}_name作为key

        for label, result in zip(labels, results):
            retrieved_nodes.setdefault(label, []).extend(
                # 对于非Attr标签，使用{标签名}_name作为key
                [
                    {
                        f"{label.lower()}_name": i["node"][f"{label.lower()}_name"],
                        "score": i["score"],
                    }
                    for i in result.records
                ]
                if label != "Attr"
                # 对于Attr标签，使用{标签名}_value作为key
                else [
                    {
                        f"{label.lower()}_value": i["node"][f"{label.lower()}_value"],
                        "score": i["score"],
                    }
                    for i in result.records
                ]
            )

        logger.info(f"2. 检索到的所有入口节点：{retrieved_nodes}")
        return retrieved_nodes

    async def generate_cypher(self, query, entry_nodes):
        """生成Cypher查询。"""
        prompt = self.generate_cypher_prompt.format_prompt(
            query=query,
            entry_nodes=entry_nodes,
            relationship_rules=self.relationship_rules,
            schema=self.neo4j_schema,
        )

        llm_output = await self.llm.ainvoke(prompt)
        logger.info(f"模型回复：{llm_output.content}")

        # 提取模型回复中的cypher语句
        cypher = extract_cypher(llm_output.content)
        logger.info(f"3. 生成的Cypher语句：{cypher}")
        return cypher

    async def validate_cypher(self, query, entry_nodes, cypher):
        """验证Cypher语句。
        1. 使用 Explain 检查Cypher语句的语法是否正确
        2. 使用 LLM 验证Cypher语法和逻辑的正确性
        """
        errors = []  # 错误列表
        # 1. 通过Explain 检查Cypher语句的语法是否正确
        try:
            self.driver.execute_query(f"EXPLAIN {cypher}")  # type: ignore # ignore
        except Exception as e:
            logger.error(f"Cypher语句语法错误：{e}")
            errors.append(e)

        # 2. 使用 LLM 验证Cypher语法和逻辑的正确性
        prompt = self.validate_cypher_prompt.format_prompt(
            query=query,
            entry_nodes=entry_nodes,
            cypher=cypher,
            schema=self.neo4j_schema,
        )
        llm_output = await self.llm.ainvoke(prompt)
        # 错误1：xxxxx
        # 错误2：xxxx
        errors.extend(llm_output.content)  # errors.extend(json.loads(llm_output.content))
        logger.info(f"4. Cypher语句验证结果：{errors}")
        return errors

    async def correct_cypher(self, query, entry_nodes, cypher, errors):
        """修正Cypher语句。"""
        prompt = self.correct_cypher_prompt.format_prompt(
            query=query,
            relationship_rules=self.relationship_rules,
            entry_nodes=entry_nodes,
            cypher=cypher,
            errors=errors,
            schema=self.neo4j_schema,
        )
        llm_output = await self.llm.ainvoke(prompt)
        cypher = extract_cypher(llm_output.content)  # type: ignore 校正后的cypher语句
        logger.info(f"5. 修正后的Cypher语句：{cypher}")
        return cypher

    async def search_graph(self,standalone_query,route_res_outputs):
        """检索知识图谱。"""
        empty_result = [Document(page_content="空")]
        # 2. 节点检索
        entry_nodes = await self.node_retrieval(route_res_outputs, top_k=10)

        # 3. 生成Cypher语句
        cypher = await self.generate_cypher(standalone_query, entry_nodes)

        if not isinstance(cypher, str) or not cypher.strip():
            logger.error("无法生成Cypher语句！")
            return empty_result

        # 4. 验证Cypher语句
        errors = await self.validate_cypher(standalone_query, entry_nodes, cypher)
        if errors:
            # 5. 校正Cypher语句
            corrected_cypher = await self.correct_cypher(standalone_query, entry_nodes, cypher, errors)

            if corrected_cypher:
                cypher = corrected_cypher

        final_cypher = self.cypher_corrector(cypher)  # 使用LangChain提供的Cypher校正器
        logger.info(f"6. 最终的Cypher语句：{final_cypher}")

        # 6. 执行Cypher语句
        results = self.driver.execute_query(final_cypher)  # type: ignore
        if not results.records:
            return empty_result

        docs = [Document(page_content=str(dict(record))) for record in results.records]
        logger.info(f"7. 检索结果：{docs}")
        return docs


    async def search(
            self,
            query: Text,
            user_id: str | None = None,
            chat_events: list[dict[str, Any]] | None = None,
    ) -> list[Document]:
        empty_result = [Document(page_content="空")]
        query = query.strip()
        if not query:
            return empty_result

        # 如果最后一条就是当前问题，将它从历史中删除
        events = list(chat_events or [])
        history_events = events
        if events:
            last_event = events[-1]
            last_role = str(last_event.get("role") or "").strip().lower()
            last_content = str(last_event.get("content") or "").strip()
            if last_role == "user" and last_content == query:
                history_events = events[:-1]

        chat_history = get_chat_history(history_events, max_messages=20)

        # 1. 路由输出
        route_res = await self.route_label(query, chat_history)

        # 问题重述
        standalone_query = route_res.standalone_query.strip() or query
        # 什么情况下不需要偶GraphRAG
        if not route_res.need_graph_search:
            local_documents = []
            if route_res.need_local_search:
                if self.local_rag is None:
                    logger.warning("LocalRAG尚未初始化")
                else:
                    local_documents = await self.local_rag.search(
                        standalone_query,
                        top_k=5,
                    )
            return local_documents
        #return [Document(page_content=route_res.answer or "暂时无法回答这个问题！")]
        tasks = []
        if route_res.need_graph_search:
            tasks.append(
                self.search_graph(
                    standalone_query,
                    route_res.outputs,
                )
            )
        if route_res.need_local_search and self.local_rag:
            tasks.append(
                self.local_rag.search(
                    standalone_query,
                    top_k=5,
                )
            )
        result_groups = await asyncio.gather(
            *tasks,
            return_exceptions=True,
        )
        documents = []
        for result in result_groups:
            if isinstance(result, Exception):
                logger.error("检索任务异常：%s", result)
                continue
            documents.extend(result)

        if not documents:
            return empty_result
        return documents



class LocalRAG:
    pass


async def test_retrieval(query):
    # 初始化GraphRAG
    embedding = BgeEmbedding()
    local_rag = LocalRAG(
        embedding=embedding,
        persist_directory="./chroma_db",
        collection_name="product_documents",
    )
    graph_rag = GraphRAG(
        embeddings=embedding,
        local_rag=local_rag,
    )
    graph_rag.connect(neo4j_url="neo4j://localhost:7687", neo4j_auth=("neo4j", "Z@mypassword01"))

    # 执行搜索
    results = await graph_rag.search(
        query=query,
        user_id="user123",
        chat_events=[{"role": "user", "content": query}]
    )

    # 输出结果
    print(f"检索结果：{results}")


if __name__ == "__main__":
    query = "推荐一款苹果品牌的手机"
    # query = "你好！"
    #query = "白色的苹果手机机身内存是多少？"
    #query = "中国科学院2023年部门总预算是多少"
    asyncio.run(test_retrieval(query))
