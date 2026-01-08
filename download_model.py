from modelscope import HubApi
from modelscope import snapshot_download

# login to ModelScope
api=HubApi()
api.login('ms-xxxxxxxxxxxxxxxxxxxxxxxx')

# download your model, the model_path is downloaded model path.
snapshot_download(model_id='modeledom/ucas_gpu_titan', local_dir='./model')