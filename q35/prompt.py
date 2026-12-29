marker='Q35_USER'
suffix=tok.apply_chat_template([{'role':'user','content':marker}],tokenize=False,
    add_generation_prompt=True,enable_thinking=False).split(marker,1)[1]
assert '</think>' in suffix,repr(suffix)
