import os
print('Environment:')
print('  HTTP_PROXY:', os.environ.get('HTTP_PROXY', 'not set'))
print('  http_proxy:', os.environ.get('http_proxy', 'not set'))
print('  NO_PROXY:', os.environ.get('NO_PROXY', 'not set'))

import sys
sys.path.insert(0, r'C:\Users\LWB\Desktop\LLMRAG')

from models.llm import LLMClient
client = LLMClient()
print('Session trust_env:', client.session.trust_env)
print('Session proxies:', client.session.proxies)

try:
    result = client.generate('Say hi', model='qwen2.5:1.5b-instruct-q4_K_M')
    print('SUCCESS:', result[:50])
except Exception as e:
    print('FAILED:', e)
