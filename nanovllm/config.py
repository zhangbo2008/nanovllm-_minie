import os
import socket
from dataclasses import dataclass
from transformers import AutoConfig


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("0.0.0.0", 0))# 绑定到本机所有网卡地址 0.0.0.0，端口号传 0。端口 0 是一个特殊值，意思是“由内核帮我选一个当前未被占用的临时端口
        return s.getsockname()[1] # getsockname() 返回绑定成功后 socket 的实际地址 (ip, port) 元组


@dataclass(slots=True)# 内存占用更小, 访问更快, 但是不会允许动态添加属性了.
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    dist_port: int = 0

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        if self.dist_port == 0:
            self.dist_port = find_free_port()
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
