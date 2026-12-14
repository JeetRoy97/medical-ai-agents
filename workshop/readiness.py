"""Small setup checks. Importing this module never downloads or loads a model."""
from pathlib import Path
import gc
import hashlib
import importlib.metadata
import json
import os
import platform

MODELS = {
    'MedGemma 2 E4B': 'google/medgemma-2-E4B-it',
    'Qwen3-VL 4B': 'Qwen/Qwen3-VL-4B-Instruct',
}


def configure_cache():
    # Respect server storage policy if the instructor runs this outside Colab.
    if Path('/content').is_dir():
        root = Path('/content/huggingface')
    elif os.environ.get('KAGGLE_KERNEL_RUN_TYPE'):
        root = Path('/kaggle/working/huggingface')
    elif Path('/raid/users/proy/models/huggingface').is_dir():
        root = Path('/raid/users/proy/models/huggingface')
    else:
        root = Path(os.environ.get('HF_HOME', '~/.cache/huggingface')).expanduser()
    os.environ.update(HF_HOME=str(root), HF_HUB_CACHE=str(root/'hub'),
                      HF_DATASETS_CACHE=str(root/'datasets'))
    return root


def get_private_token():
    token = None
    try:
        from google.colab import userdata
        token = userdata.get('HF_TOKEN')
    except ImportError:
        if os.environ.get('KAGGLE_KERNEL_RUN_TYPE'):
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret('HF_TOKEN')
        else:
            token = os.environ.get('HF_TOKEN')
    except Exception:
        raise RuntimeError('Add HF_TOKEN in Colab Secrets and enable Notebook access.') from None
    if not token:
        raise RuntimeError('HF_TOKEN is missing. Add it to the platform Secrets; never paste it in a cell.')
    return token


def check_hf_access():
    from huggingface_hub import HfApi, hf_hub_download
    token = get_private_token()
    try:
        HfApi().whoami(token=token)
    except Exception:
        raise RuntimeError('HF authentication failed. Check that HF_TOKEN is valid and enabled.') from None
    results = {}
    for label, model_id in MODELS.items():
        try:
            info = HfApi().model_info(model_id, token=token)
            # Download actual gated content, not just the publicly visible model card.
            hf_hub_download(model_id, 'config.json', revision=info.sha, token=token)
            results[label] = {'status': 'PASS', 'model_id': model_id, 'revision': info.sha}
        except Exception as error:
            response = getattr(error, 'response', None)
            results[label] = {'status': 'FAIL', 'model_id': model_id,
                              'http_status': getattr(response, 'status_code', None),
                              'error_type': type(error).__name__,
                              'next_step': 'Check model access terms, Read-token permissions and Internet connectivity.'}
    # Only safe metadata leaves this function. The token is never written to a report.
    return results


def check_gpu():
    import torch
    result = {'torch': torch.__version__, 'cuda_build': torch.version.cuda,
              'available': torch.cuda.is_available()}
    if result['available']:
        props = torch.cuda.get_device_properties(0)
        result.update(name=props.name, memory_gib=round(props.total_memory/1024**3, 1))
    return result


def check_data(root):
    root = Path(root)
    release = json.loads((root.parent/'data_checksums.json').read_text())
    for item in release['files']:
        path = root/item['path']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Missing or changed dataset file: '+item['path'])
    manifest = json.loads((root/'manifest.json').read_text())
    assert len(manifest['cases']) == 10, 'Expected ten workshop cases.'
    from PIL import Image
    for case in manifest['cases']:
        with Image.open(root/case['prescription']['image_path']) as image:
            image.verify()
        for doc in case['documents']:
            assert (root/doc['path']).is_file()
    return {'status': 'PASS', 'patients': len(manifest['cases']),
            'verified_files': len(release['files']), 'bytes': release['bytes']}


def check_graph():
    from typing import TypedDict
    from langgraph.graph import StateGraph, START, END
    class State(TypedDict):
        trace: list[str]
    def receive(state):
        return {'trace': state['trace']+['reception']}
    def review(state):
        return {'trace': state['trace']+['quality_check']}
    graph = StateGraph(State)
    graph.add_node('reception', receive)
    graph.add_node('quality_check', review)
    graph.add_edge(START, 'reception')
    graph.add_edge('reception', 'quality_check')
    graph.add_edge('quality_check', END)
    result = graph.compile().invoke({'trace': []})
    assert result['trace'] == ['reception', 'quality_check']
    return {'status': 'PASS', 'trace': result['trace'],
            'scope': 'Dependency check only: these two nodes do not call an LLM.'}


def decode_answer(processor, ids, prefix, is_medgemma=False):
    if not is_medgemma:
        return processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
    # Gemma 4 uses response channels. Parse the final content using its template prefix.
    raw = processor.decode(ids, skip_special_tokens=False)
    content = processor.parse_response(raw, prefix=prefix).get('content', '')
    if isinstance(content, list):
        content = ''.join(item.get('text', '') for item in content if isinstance(item, dict))
    return content.strip()


class SmokeModel:
    """Same interface for both models. One GPU and one image per check."""
    def __init__(self, choice, revision):
        import torch
        from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig
        if not torch.cuda.is_available():
            raise RuntimeError('No CUDA GPU. Select a GPU runtime, connect, then rerun the GPU check.')
        self.model = None
        self.processor = None
        self.choice, self.revision = choice, revision
        self.model_id = MODELS[choice]
        self.torch = torch
        access = dict(revision=revision, token=get_private_token(), trust_remote_code=False)
        self.processor = AutoProcessor.from_pretrained(self.model_id, **access)
        if choice.startswith('Qwen'):
            # Bound visual tokens so that the readiness check fits a small GPU.
            self.processor.image_processor.max_pixels = 512*512
            if isinstance(getattr(self.processor.image_processor, 'size', None), dict):
                self.processor.image_processor.size['longest_edge'] = 512*512
        else:
            # Match the intake notebook's MedGemma image budget on a T4.
            self.processor.image_processor.max_soft_tokens = 280
            self.processor.image_processor.image_seq_length = 280
            self.processor.image_seq_length = 280
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                  bnb_4bit_use_double_quant=True,
                                  bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForMultimodalLM.from_pretrained(self.model_id, **access, quantization_config=quant,
                                        dtype=torch.float16, device_map={'': 0},
                                        attn_implementation='sdpa').eval()

    def ask(self, prompt, image=None):
        content = []
        if image is not None:
            from PIL import Image
            with Image.open(image) as picture:
                content.append({'type': 'image', 'image': picture.convert('RGB')})
        content.append({'type': 'text', 'text': prompt})
        messages = [{'role': 'user', 'content': content}]
        template_options = {'enable_thinking': False} if self.choice.startswith('MedGemma') else {}
        inputs = self.processor.apply_chat_template(messages, tokenize=True,
                    add_generation_prompt=True, return_dict=True, return_tensors='pt',
                    **template_options)
        inputs = inputs.to('cuda:0')
        for key, value in inputs.items():
            if self.torch.is_floating_point(value):
                inputs[key] = value.to(self.torch.float16)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=64, do_sample=False,
                                         pad_token_id=self.processor.tokenizer.eos_token_id)
        ids = output[0, inputs['input_ids'].shape[-1]:]
        text = decode_answer(self.processor, ids, inputs['input_ids'],
                             is_medgemma=self.choice.startswith('MedGemma'))
        if not text:
            raise RuntimeError('Generation completed but returned no visible text.')
        return {'output': text, 'generated_tokens': len(ids),
                'hit_token_limit': len(ids) >= 64}

    def unload(self):
        self.model = None
        self.processor = None
        gc.collect()
        self.torch.cuda.empty_cache()


def save_report(path, checks, repo_commit):
    versions = {}
    for package in ['torch', 'transformers', 'accelerate', 'bitsandbytes', 'huggingface-hub', 'langgraph']:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'not installed'
    complete = (checks.get('gpu', {}).get('available') is True
                and checks.get('data', {}).get('status') == 'PASS'
                and checks.get('graph', {}).get('status') == 'PASS'
                and checks.get('hf', {}).get('MedGemma 2 E4B', {}).get('status') == 'PASS'
                and all(checks.get('inference', {}).get(k, {}).get('status') == 'PASS'
                        for k in ['text', 'image'])
                and checks.get('inference', {}).get('model') == 'MedGemma 2 E4B')
    report = {'ready_for_medgemma': complete, 'python': platform.python_version(),
              'repo_commit': repo_commit, 'versions': versions, 'checks': checks,
              'interpretation': 'Execution readiness only; not an evaluation of clinical correctness.'}
    Path(path).write_text(json.dumps(report, indent=2)+'\n')
    return report
