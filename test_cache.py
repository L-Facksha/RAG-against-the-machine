
from src.__main__ import CLI

cli = CLI()

print("--- First call ---")
result1 = cli.answer("What is max_lora_rank?")

print("--- Second call ---")
result2 = cli.answer("What is max_lora_rank?")

print("Same result:", result1 == result2)
print("Cache info:", CLI.answer.cache_info())

print("--- Clear cache ---")

print("Cache info:", CLI.answer.cache_info())

print("--- Third call ---")
result3 = cli.answer("What is max_lora_rank?")

print("Same result:", result1 == result3)
print("Cache info:", CLI.answer.cache_info())
