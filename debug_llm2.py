import os
import sys

print('=== Step 1: Clear proxy env ===')
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
for key in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy']:
    os.environ.pop(key, None)

print('  Environment:')
print('    HTTP_PROXY:', os.environ.get('HTTP_PROXY', 'not set'))
print('    http_proxy:', os.environ.get('http_proxy', 'not set'))

print('\n=== Step 2: Clear cached modules ===')
for mod_name in list(sys.modules.keys()):
    if 'requests' in mod_name or 'urllib' in mod_name:
        del sys.modules[mod_name]
print('  Cleared requests/urllib modules')

print('\n=== Step 3: Import requests and disable proxy ===')
import requests
requests.trust_env = False
print('  requests.trust_env =', requests.trust_env)

print('\n=== Step 4: Add path and import config ===')
sys.path.insert(0, r'C:\Users\LWB\Desktop\LLMRAG')
from config import rag_config
print('  Imported rag_config')

print('\n=== Step 5: Import fine_ranker ===')
from retrieval.fine_ranker import FineRanker
print('  Imported FineRanker')

print('\n=== Step 6: Import LLMClient ===')
from models.llm import LLMClient
print('  Imported LLMClient')

print('\n=== Step 7: Create LLMClient and test ===')
client = LLMClient()
print('  Session trust_env:', client.session.trust_env)
print('  Session proxies:', client.session.proxies)

try:
    result = client.generate('Say hi', model='qwen2.5:1.5b-instruct-q4_K_M')
    print('  SUCCESS:', result[:50])
except Exception as e:
    print('  FAILED:', e)
