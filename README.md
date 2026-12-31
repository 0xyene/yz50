# YZ50

My weekly assignment work for **[YZ50](https://yz50.ai/)** — a 12-week intensive program that takes participants in Turkey and trains them to build AI models from scratch rather than call them through an API.

The curriculum follows Andrej Karpathy's *Zero to Hero* path: a single neuron written without libraries, then autograd, PyTorch, character-level language models, embeddings and backpropagation by hand, ending in a small GPT built from the ground up. Mentored by researchers from Freya (YC S25).The program's stated goal is producing AI models in Turkey, not just users of them.

**Try the Demo Day model:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/0xyene/yz50/blob/main/demo-day/yz50_tts_demo.ipynb) — type a Turkish sentence and hear it in my voice (Runtime → Run all). [Presentation with audio](https://0xyene.github.io/yz50/demo-day/page/) · [Model on Hugging Face](https://huggingface.co/oxyene/yz50-tts)


| Week | Topic | Files | Video (Turkish) |
|---|---|---|---|
| 1 | Single neuron → layer → loss → manual parameter search → numerical gradient descent | [`w1/`](w1/) | [▶ watch](https://youtu.be/xfeZc2wgHco) |
| 2 | Backpropagation: a small micrograd — `Value` autograd engine, `backward()`, and an MLP trained with gradient descent | [`w2/`](w2/) | [▶ watch](https://youtu.be/6lc6fQNhuEE) |
| 3 | Bigram character language model, built by counting and again as a single-layer network trained with gradient descent; negative log likelihood, smoothing, and the same two models rerun on Turkish names | [`w3/`](w3/) | [▶ watch](https://youtu.be/mOg75QSEMgs) |
| 4 | MLP language model over a three-character context: learned embeddings, minibatch training and a learning rate sweep, then a look inside the network — high initial loss, tanh saturation, Kaiming init and BatchNorm — and the same model on Turkish names | [`w4/`](w4/) | [▶ watch](https://youtu.be/1_yKeZfmgVw) |
| 5 | Backpropagation by hand: the week 4 model written as single operations, the gradient of every intermediate derived manually and checked against autograd | [`w5/`](w5/) | [▶ watch](https://youtu.be/3EEH55u7EFo) |
| 6 | WaveNet: the week 4 model rebuilt from layer classes, context 3 → 8, characters fused two at a time in a three-level tree, a BatchNorm bug on 3D input found and fixed, and the model on Turkish names | [`w6/`](w6/) | [▶ watch](https://youtu.be/Z8z1o16tcR4) |
| 7 | GPT from scratch, part 1: a character tokenizer and bigram baseline on Tiny Shakespeare, averaging over the past with a lower-triangular matrix and softmax, and a single self-attention head with positional embeddings and √head_size scaling, trained inside the language model | [`w7/`](w7/) | [▶ watch](https://youtu.be/d3T2BO2Sm4k) |
| 8 | GPT from scratch, part 2: multi-head attention, then the Transformer block built one piece at a time — feedforward, residual connections, LayerNorm — with the val loss after each, the model scaled up with dropout on a GPU, and the same model trained on a Turkish corpus of newspaper columns | [`w8/`](w8/) | [▶ watch](https://youtu.be/Gf4T_sxAcVE) |
| 9 | GPT tokenizer from scratch: Unicode code points against UTF-8 bytes for Turkish text, byte pair encoding trained on the Turkish corpus, `encode` / `decode` with a round-trip check, GPT-4's regex split before training, and token counts for Turkish against English with tiktoken | [`w9/`](w9/) | [▶ watch](https://youtu.be/_VgR1pxZtyI) |
| 10 | GPT-2 from scratch, part 1: the pretrained 124M weights from Hugging Face inspected, a GPT-2 module written from the week 8 GPT with those weights loaded and its logits matched against Hugging Face, top-k sampling in English and Turkish, and a random model's first loss with a single-batch overfit test | [`w10/`](w10/) | [▶ watch](https://youtu.be/lTQWbEj1uM8) |
| 11 | GPT-2 from scratch, part 2: a data loader, weight tying and the GPT-2 initialization, training made 11× faster on an A100 one step at a time (TF32, bfloat16, torch.compile, flash attention, vocab 50,304) with every step measured, then AdamW, gradient clipping, a warmup + cosine learning rate, weight decay on 2D tensors only and gradient accumulation to a 524,288-token batch | [`w11/`](w11/) | [▶ watch](https://youtu.be/LPhCgg7oP48) |
| 12 | GPT-2 from scratch, part 3: 100M tokens of FineWeb-Edu in token shards, validation loss and text samples during training, 600 steps (315M tokens) on an A100 down to a validation loss of 4.83, and HellaSwag on 1,000 examples: 28.4% for my model against 33.6% for OpenAI's GPT-2 | [`w12/`](w12/) | [▶ watch](https://youtu.be/CQVFEAqQdSE) |
| Demo Day | A Turkish speech GPT trained from scratch on Mimi codec tokens (99M parameters, 356 hours of speech), then fine-tuned on 300 sentences that I recorded: 3.45% WER on Freya-TR-Eval after pretraining, and an HTML presentation with the audio | [`demo-day/`](demo-day/) | |

Each week's folder has its own README with the assignment list. Each week also has a walkthrough video, in Turkish, explaining the code.
