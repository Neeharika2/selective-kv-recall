# Preserve E4.3's cached history. Derive the assistant prefix from Qwen3's template.
marker='E44_USER_CONTENT'
template=tok.apply_chat_template([{'role':'user','content':marker}],tokenize=False,
                                 add_generation_prompt=True,enable_thinking=False)
suffix=template.split(marker,1)[1]
assert '<think>' in suffix and '</think>' in suffix, repr(suffix)
print('Non-thinking suffix',repr(suffix))
def prepare(q):
    ids=encode(q['question']+suffix)
    return dict(q,ids=ids,limit=32)

def check_prompt(rec):
    system,body=rec['history'].removeprefix('<|im_start|>system\n').split('<|im_end|>\n<|im_start|>user\n',1)
    q=rec['qs'][0]
    text=tok.apply_chat_template([dict(role='system',content=system),
        dict(role='user',content=body+q['question'])],tokenize=False,
        add_generation_prompt=True,enable_thinking=False)
    assert encode(text)==encode(rec['history'])+prepare(q)['ids']
