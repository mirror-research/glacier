# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright 2026 Mirror; adapted InternVL conventions: Copyright 2023/2024 OpenGVLab, MIT.
"""Local staged inference port of the evaluated NF4/BF16 path (CUDA). Pinned snapshot required.
Without CUDA it falls back to unquantized BF16 on Apple MPS or CPU: slower, more memory, not the measured configuration.
The upstream model README supplies its own preprocessing code, and its reviewed custom code supplies the chat template.
No upstream model weights or code are bundled.
"""
import ast,re,copy,math,statistics,time,json,os,ctypes,gc
from pathlib import Path
from glacier.actions import parse
BASE_MODEL="OS-Copilot/OS-Atlas-Pro-4B"
REVISION="06b790b907d82f29bb317ba889e6888805953036"
MODEL=None
DEVICE="cuda"

def pick_device():
 import torch
 if torch.cuda.is_available():return "cuda"
 if getattr(torch.backends,"mps",None) is not None and torch.backends.mps.is_available():return "mps"
 return "cpu"

def sync():
 import torch
 if DEVICE=="cuda":torch.cuda.synchronize()
 elif DEVICE=="mps":torch.mps.synchronize()

def release_idle_memory(stage,case=None):
 import torch
 sync();gc.collect()
 if os.name=="posix":
  libc=ctypes.CDLL(None)
  if hasattr(libc,"malloc_trim"):libc.malloc_trim(0)
 if DEVICE=="cuda":
  torch.cuda.empty_cache();torch.cuda.synchronize()
  return {"allocated":torch.cuda.memory_allocated(),"reserved":torch.cuda.memory_reserved()}
 if DEVICE=="mps":torch.mps.empty_cache()
 return {"allocated":None,"reserved":None}

# Upstream: OS-Atlas-Pro-4B pinned model card (Apache-2.0 designation);
# InternVL2-4B image helpers build_transform, find_closest_aspect_ratio,
# dynamic_preprocess, load_image (OpenGVLab MIT). Extracted verbatim at runtime,
# not reimplemented or vendored. Atlas uses max_num=6 by default.
def processor():
 import torch
 from PIL import Image
 from transformers import AutoTokenizer
 tokenizer=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True,local_files_only=True,use_fast=False)
 card=(MODEL/'README.md').read_text();code=re.search(r'```python\n(.*?)```',card,re.S).group(1);tree=ast.parse(code);functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name in('build_transform','find_closest_aspect_ratio','dynamic_preprocess','load_image')];assert len(functions)==4
 import torchvision.transforms as T
 from torchvision.transforms.functional import InterpolationMode
 ns={'torch':torch,'T':T,'InterpolationMode':InterpolationMode,'Image':Image,'IMAGENET_MEAN':(.485,.456,.406),'IMAGENET_STD':(.229,.224,.225)};exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),'pinned-official-pure-Atlas-preprocessing','exec'),ns)
 system=next(ast.literal_eval(n.value)for n in tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='sys_prompt'for t in n.targets));return tokenizer,ns['load_image'],system

# Closely adapted InternVL chat template conventions (OpenGVLab MIT).
def template(model):
 from transformers.dynamic_module_utils import get_class_from_dynamic_module
 cls=get_class_from_dynamic_module('modeling_internvl_chat.InternVLChatModel',str(MODEL),local_files_only=True);module=__import__(cls.__module__,fromlist=['get_conv_template']);return module.get_conv_template(model.template)

# Closely adapted InternVL chat image-context/turn serialization conventions
# (OpenGVLab MIT); Mirror preserves original observable goals/history.
def native_inputs(model,tokenizer,load_image,system,row,answer=None):
 import torch
 from PIL import Image
 q=prompt(row,system);pixels=load_image(row['image'],max_num=6).to(DEVICE,dtype=torch.bfloat16);conv=template(model);conv.append_message(conv.roles[0],q);conv.append_message(conv.roles[1],None);text=conv.get_prompt();tokens='<img>'+'<IMG_CONTEXT>'*(model.num_image_token*pixels.shape[0])+'</img>';text=text.replace('<image>',tokens,1);batch=tokenizer(text,return_tensors='pt');n=batch['input_ids'].shape[1];labels=None;spans=None
 if answer is not None:
  target=tokenizer(answer+conv.sep,add_special_tokens=False,return_tensors='pt')['input_ids'];batch['input_ids']=torch.cat((batch['input_ids'],target),dim=1);batch['attention_mask']=torch.ones_like(batch['input_ids']);labels=torch.full_like(batch['input_ids'],-100);labels[:,n:]=target;spans=(n,n+target.shape[1])
 assert batch['input_ids'].shape[1]<=8192,'No silent goal/history truncation';batch={k:v.to(DEVICE)for k,v in batch.items()};return pixels,batch,labels.to(DEVICE)if labels is not None else None,{'input_tokens':n,'image_tiles':pixels.shape[0],'image_tokens':model.num_image_token*pixels.shape[0],'answer_positions':spans,'prompt':q}

# InternVL extract_feature/generate API (OpenGVLab MIT); Mirror deterministic
# generation, adapter integration and allocator management.
def infer(model,tokenizer,load_image,system,row):
 import torch
 start=time.monotonic();release_idle_memory('before-decision',row['id'])
 pixels,batch,_,detail=native_inputs(model,tokenizer,load_image,system,row);sync();prepared=time.monotonic();conv=template(model);eos=tokenizer.convert_tokens_to_ids(conv.sep)
 with torch.inference_mode():
  # The official generate method explicitly accepts these same visual_features.
  # Preserve the complete official tile batch, then release idle vision scratch
  # before autoregressive language decoding rather than retaining its cache.
  features=model.extract_feature(pixels)
  release_idle_memory('after-native-vision-before-decoding',row['id'])
  out=model.generate(pixel_values=pixels,visual_features=features,**batch,max_new_tokens=160,do_sample=False,eos_token_id=eos,pad_token_id=tokenizer.pad_token_id)
 sync();generated=time.monotonic();raw=tokenizer.batch_decode(out,skip_special_tokens=True)[0].split(conv.sep)[0].strip();ntokens=out.shape[1]
 peak_allocated=torch.cuda.max_memory_allocated()if DEVICE=='cuda'else None;peak_reserved=torch.cuda.max_memory_reserved()if DEVICE=='cuda'else None
 del pixels,batch,features,out
 after=release_idle_memory('after-decision',row['id']);end=time.monotonic()
 return raw,{'preprocessing_ms':1000*(prepared-start),'generation_ms':1000*(generated-prepared),'cleanup_ms':1000*(end-generated),'decision_ms':1000*(end-start),'generated_tokens':ntokens,'CUDA_allocated_after_release':after['allocated'],'CUDA_reserved_after_release':after['reserved'],'CUDA_peak_allocated_worker':peak_allocated,'CUDA_peak_reserved_worker':peak_reserved,**{k:v for k,v in detail.items()if k not in('prompt','answer_positions')}}

# Pinned OS-Atlas model-card action system prompt; Apache-2.0 card.
def prompt(row,system):
 history=row.get("history",[])
 return system.format(row['goal']).replace('History: null','History: '+json.dumps(history,ensure_ascii=False))

# Pinned upstream OS-Atlas/InternVL/Phi-3 model class and loader interface;
# model source loaded from separately provided snapshot with original notices.
def load_local(snapshot,adapter):
 """Load pinned local model and adapter. Explicit paths prevent uncontrolled network transfers."""
 global MODEL,DEVICE
 MODEL=Path(snapshot).resolve()
 import torch,psutil
 DEVICE=pick_device();cuda=DEVICE=="cuda"
 if cuda:import bitsandbytes as bits
 else:print(f"No CUDA GPU found: loading unquantized BF16 on {DEVICE}. Needs about 9 GB free memory and is slower than the measured NF4 CUDA path.",flush=True)
 from safetensors import safe_open
 from transformers import AutoConfig,BitsAndBytesConfig
 from transformers.dynamic_module_utils import get_class_from_dynamic_module
 from accelerate import init_empty_weights
 from accelerate.utils import set_module_tensor_to_device
 from transformers.integrations.bitsandbytes import replace_with_bnb_linear,set_module_quantized_tensor_to_device
 from peft import LoraConfig,get_peft_model
 from peft.utils.save_and_load import set_peft_model_state_dict,get_peft_model_state_dict
 from safetensors.torch import load_file
 def guard():
  if psutil.virtual_memory().available<2*1024**3:raise MemoryError("Host RAM below 2 GiB floor")
 guard()
 config=AutoConfig.from_pretrained(MODEL,trust_remote_code=True,local_files_only=True)
 config.llm_config._attn_implementation="sdpa";config.vision_config.use_flash_attn=False
 cls=get_class_from_dynamic_module("modeling_internvl_chat.InternVLChatModel",str(MODEL),local_files_only=True)
 module=__import__(cls.__module__,fromlist=["Phi3ForCausalLM"])
 module.Phi3ForCausalLM._supports_sdpa=True;module.Phi3ForCausalLM._supports_cache_class=False
 bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=["vision_model","mlp1","lm_head"]) if cuda else None
 if cuda:torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(0.88);torch.backends.cuda.matmul.allow_tf32=False
 with init_empty_weights():model=cls(config)
 assert sum(p.numel() for p in model.parameters())==4146868224
 if cuda:model=replace_with_bnb_linear(model,modules_to_not_convert=["vision_model","mlp1","lm_head"],quantization_config=bnb)
 files={}
 for name,file in json.loads((MODEL/"model.safetensors.index.json").read_text())["weight_map"].items():files.setdefault(file,[]).append(name)
 for file,names in files.items():
  fd=os.open(MODEL/file,os.O_RDONLY)
  try:
   for name in names:
    guard()
    with safe_open(MODEL/file,framework="pt",device="cpu") as opened:
     tensor=opened.get_tensor(name);old=model.get_parameter(name);assert tuple(old.shape)==tuple(tensor.shape)
     if cuda and isinstance(old,bits.nn.Params4bit):set_module_quantized_tensor_to_device(model,name,"cuda",value=tensor)
     else:set_module_tensor_to_device(model,name,DEVICE,value=tensor,dtype=torch.bfloat16 if tensor.is_floating_point() else tensor.dtype)
     sync();del tensor,old
    gc.collect()
    if os.name=="posix" and hasattr(ctypes.CDLL(None),"malloc_trim"):ctypes.CDLL(None).malloc_trim(0)
    if hasattr(os,"posix_fadvise"):os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
  finally:os.close(fd)
 assert not any(p.device.type=="meta" for p in model.parameters())
 if cuda:model.is_loaded_in_4bit=True;model.is_quantized=True;model.quantization_method="bitsandbytes";model.config.quantization_config=bnb
 model.hf_device_map={"":DEVICE}
 model.eval();model.requires_grad_(False)
 tok,vision,system=processor();model.img_context_token_id=tok.convert_tokens_to_ids("<IMG_CONTEXT>")
 assert model.img_context_token_id!=tok.unk_token_id
 cfg=LoraConfig.from_pretrained(str(adapter),local_files_only=True)
 cfg.inference_mode=False
 assert cfg.r==8 and cfg.lora_alpha==16 and len(cfg.target_modules)==32
 torch.manual_seed(44001)
 model=get_peft_model(model,cfg)
 model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
 model.language_model.config.use_cache=False
 for base in (model.get_base_model(),model.language_model):
  if hasattr(base,"_require_grads_hook"):base.disable_input_require_grads()
 import functools
 model.language_model.model._gradient_checkpointing_func=functools.partial(torch.utils.checkpoint.checkpoint,use_reentrant=False)
 state=load_file(str(Path(adapter)/"adapter_model.safetensors"))
 set_peft_model_state_dict(model,state)
 actual=get_peft_model_state_dict(model)
 assert set(state)==set(actual) and all(torch.equal(v.detach().cpu(),state[k]) for k,v in actual.items()),"Adapter reload tensor mismatch"
 assert sum(v.numel() for v in state.values())==3145728
 model.eval();model.vision_model.eval();model.requires_grad_(False)
 return model,tok,vision,system

def predict(loaded,goal,screenshot,history=()):
 model,tok,vision,system=loaded
 raw,timing=infer(model,tok,vision,system,{"id":"local-example","goal":goal,"history":list(history),"image":str(screenshot)})
 return {"raw":raw,"action":parse(raw),"timing":timing}
