import time
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import langchain
from langchain.llms import OpenAI
from langchain.cache import GPTCache

from gptcache import Cache
from gptcache.adapter.api import init_similar_cache
from gptcache.embedding import Huggingface
from langchain_community.llms.ollama import Ollama


def init_gptcache(cache_obj: Cache, llm_string: str):
    init_similar_cache(
        cache_obj=cache_obj,
        embedding=Huggingface(model="GanymedeNil/text2vec-large-chinese")
    )


langchain.llm_cache = GPTCache(init_gptcache)

llm = Ollama(
            model="deepseek-r1:1.5b",
            base_url="http://localhost:11434",
            temperature=0.7
        )

start_time = time.time()
print(llm('什么是AI？'))
print('no cache: ', time.time() - start_time)

start_time = time.time()
print(llm('请问，什么是AI？'))
print('cached: ', time.time() - start_time)
