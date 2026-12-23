from pathlib import Path
import tempfile, json, sys, io, tarfile, hashlib
from unittest.mock import patch
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parent))
import remote_worker as w
class Tok:
    eos_token_id=248046
    chat_template="present"
    def apply_chat_template(self,messages,tokenize,add_generation_prompt,enable_thinking):
        assert enable_thinking and add_generation_prompt and not tokenize
        return "S"+messages[0]['content']+'U'+messages[1]['content']+'<think>\n'
    def save_pretrained(self,p):assert Path(p).is_dir()
tok=Tok()
class Engine:
    def __init__(self,**kwargs):
        assert kwargs['model'].endswith(('model','/merged'))
        assert kwargs['dtype']=='bfloat16' and kwargs['max_model_len']==16384
        self.calls=0
    def generate(self,prompts,params,use_tqdm):
        assert params.n==1 and params.skip_special_tokens is False
        self.calls+=1
        if self.calls==1:
            assert len(prompts)==3 and params.seed==2026 and params.temperature==0.35 and params.top_p==.95 and params.max_tokens==5888
            texts=['unclosed<|im_end|>', 'already</think>\nyes', 'interrupted']
        else:
            assert len(prompts)==2 and params.seed is None and params.temperature==0 and params.max_tokens==256
            assert prompts[0].endswith('unclosed\n</think>\n')
            assert prompts[1].endswith('interrupted\n</think>\nFINAL_ANSWER: ')
            texts=['fixed','C']
        return [NS(outputs=[NS(text=t,token_ids=[2,3],finish_reason='stop')]) for t in texts]
class Merge:
    def merge_and_unload(self):
        return NS(save_pretrained=lambda path,safe_serialization:Path(path).mkdir())
def mk_tar(path,link=False):
    config={"base_model_name_or_path":"Qwen/Qwen3.5-9B","r":64,"lora_alpha":128}
    with tarfile.open(path,'w:gz') as tf:
        for name,data in [('adapter_config.json',json.dumps(config).encode()),('adapter_model.safetensors',b'data'),('../../bad',b'no')]:
            info=tarfile.TarInfo('adapter_E_exec_recover/'+name)
            if link and 'safetensors' in name:
                info.type=tarfile.SYMTYPE;info.linkname='/dev/null';tf.addfile(info)
            else:
                info.size=len(data);tf.addfile(info,io.BytesIO(data))
    return w.file_sha256(path)
torch=NS(cuda=NS(empty_cache=lambda:None, is_bf16_supported=lambda:True, get_device_name=lambda:'mock', get_device_properties=lambda i:NS(total_memory=23*2**30)),bfloat16='bfloat16',__version__='mock')
peft=NS(PeftModel=NS(from_pretrained=lambda *a,**k:Merge()))
hf=NS(AutoTokenizer=NS(from_pretrained=lambda *a,**k:tok),AutoModelForImageTextToText=NS(from_pretrained=lambda *a,**k:NS()), __version__='mock')
vllm=NS(LLM=Engine,SamplingParams=NS,__version__='0.35.0')
request={'arm':'stock','queries':[['sys','one'],['sys','two'],['You are E_stem, a ...','three']],'max_tokens':6144,'rf_toks':256,'temp':.35,'seed':2026}
with patch.dict(sys.modules,torch=torch,vllm=vllm,peft=peft,transformers=hf), tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);(root/'model').mkdir()
    (root/'model/config.json').write_text(json.dumps({'model_type':'qwen3_5','text_config':{'hidden_size':4096,'num_hidden_layers':32}}))
    archive=root/'adapter_E_exec_recover_v3.tar.gz'
    digest=mk_tar(archive)
    try:w.serve(root,'v3')
    except ValueError:pass
    else:raise AssertionError
    assert 'SHA-256' in json.loads((root/'error_v3.json').read_text())['error']
    w.ADAPTER_SHA256['v3']=mk_tar(archive,link=True)
    try:w.serve(root,'v3')
    except ValueError:pass
    else:raise AssertionError
    assert 'member type' in json.loads((root/'error_v3.json').read_text())['error']
    w.ADAPTER_SHA256['v3']=mk_tar(archive)
    for arm in ('stock','v3'):
        raw=json.dumps({**request,'arm':arm},indent=2).encode()
        (root/f'request_{arm}.json').write_bytes(raw)
        (root/'request_v1.json').write_text('{"arm":"v1"}')
        (root/'request_answered.json').write_text('{invalid')
        (root/'response_answered.json').write_bytes(b'old')
        def done(seconds):
            ready=json.loads((root/f'ready_{arm}.json').read_text())
            assert ready['arm']==arm and ready['merged']==(arm!='stock')
            assert ready['adapter_sha256']==w.ADAPTER_SHA256.get(arm)
            (root/f'STOP_{arm}').touch()
        with patch.object(w.time,'sleep',done):w.serve(root,arm)
        assert not (root/f'ready_{arm}.json').exists()
        assert not (root/f'error_{arm}.json').exists()
        out=json.loads((root/f'response_{arm}.json').read_bytes())
        assert out['request_sha256']==hashlib.sha256(raw).hexdigest()
        assert out['metadata']['forced_indices']==[0,2]
        assert out['outputs']==[['unclosed\n</think>\nfixed',4],['already</think>\nyes',2],['interrupted\n</think>\nFINAL_ANSWER: C',4]]
        assert not (root/'response_v1.json').exists()
        assert not (root/'bad').exists()
        assert (root/'response_answered.json').read_bytes()==b'old'
        assert not list(root.glob('merge_*'))
    w.serve(root,'stock')
    (root/'STOP_stock').unlink()
    (root/'request_error.json').write_text(json.dumps({**request,'rf_toks':6144}))
    try:w.serve(root,'stock')
    except ValueError: pass
    else: raise AssertionError
    err=json.loads((root/'error_stock.json').read_text())
    assert err['type']=='ValueError' and err['request']=='request_error.json'
    assert not (root/'response_error.json').exists()
    (root/'request_error.json').unlink()
    with patch.object(w.time,'monotonic',side_effect=[0,901]):w.serve(root,'stock')
    assert not (root/'ready_stock.json').exists()
    assert not (root/'error_stock.json').exists()
    class NoReserve:
        def generate(self,prompts,params,use_tqdm):
            assert params.max_tokens==8192 and params.top_p==1.0
            return [NS(outputs=[NS(text='unfinished',token_ids=[1],finish_reason='length')])]
    assert w.generate(NoReserve(),tok,{**request,'queries':[['S','U']],'max_tokens':8192,'temp':0.,'rf_toks':0})==([['unfinished',1]],[])
    print('PASS archive checks, no path extraction, stock and fresh merge, atomic queue, wrong arm and prior response ignored, SHA over raw bytes, RF, MMLU, STOP, timeout, failure, no RF.')
