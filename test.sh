curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": [
      "你好？",
      "CUDA的全称是？",
      "CUDA中cudaMalloc函数的作用和参数要求是？",
      "CUDA中的blockIdx内置变量的含义是什么？",
      "在CUDA编程中，如何通过共享内存双缓冲优化算子的流水线执行？",
      "Triton如何通过内存预取提升数据访问效率？"
    ]
  }'
