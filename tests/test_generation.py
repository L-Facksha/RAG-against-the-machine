
from src.generation.augmentation import augment_prompt
from src.generation.generation import generate_answer


evidence = """
def _use_captured_graph(
    self,
    batch_size: int,
    decode_only: bool,
    max_decode_seq_len: int,
    max_encoder_seq_len: int = 0,
) -> bool:
    return (
        decode_only
        and not self.runner.model_config.enforce_eager
        and max_decode_seq_len <= self.runner.max_seq_len_to_capture
        and max_encoder_seq_len <= self.runner.max_seq_len_to_capture
        and batch_size <= self.runner.max_batchsize_to_capture
    )

def _get_cuda_graph_pad_size(
    self,
    num_seqs: int,
    max_decode_seq_len: int,
    max_encoder_seq_len: int = 0,
) -> int:
    decode_only = self.decode_only
    if not decode_only:
        return -1

    batch_size = num_seqs
    if not self._use_captured_graph(
        batch_size,
        decode_only,
        max_decode_seq_len,
        max_encoder_seq_len,
    ):
        return -1

    graph_batch_size = self.runner.vllm_config.pad_for_cudagraph(
        batch_size
    )
    assert graph_batch_size >= batch_size
    return graph_batch_size - batch_size
"""

question = (
    "What conditions must be met for vLLM's ModelRunner "
    "to use CUDA graphs instead of the regular model?"
)

prompt = augment_prompt(question, [evidence])

print(generate_answer(prompt))
