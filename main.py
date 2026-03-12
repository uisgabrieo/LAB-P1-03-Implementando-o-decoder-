import numpy as np
from decoder import TransformerDecoder, calcular_softmax

seed = np.random.default_rng().integers(0, 2**31)
decoder = TransformerDecoder(dim_modelo=512, semente=int(seed))

print("=" * 60)
print("TAREFA 1: Máscara Causal")
print("=" * 60)

seq_len, d_k = 5, 8
rng = np.random.default_rng()
Q = rng.standard_normal((seq_len, d_k))
K = rng.standard_normal((seq_len, d_k))

mask = TransformerDecoder.criar_mascara_causal(seq_len)
scores = Q @ K.T / np.sqrt(d_k)
attn_weights = calcular_softmax(scores + mask)

print("\nMáscara M:")
print(mask)
print("\nPesos de atenção após Softmax (futuros devem ser 0.0):")
print(np.round(attn_weights, 4))

print("\n" + "=" * 60)
print("TAREFA 2: Cross-Attention")
print("=" * 60)

batch_size, src_len, tgt_len = 1, 10, 4
rng = np.random.default_rng()
encoder_out   = rng.standard_normal((batch_size, src_len, decoder.dim_modelo))
decoder_state = rng.standard_normal((batch_size, tgt_len, decoder.dim_modelo))

output, weights = decoder.atencao_cruzada(encoder_out, decoder_state)

print(f"\nencoder_out shape   : {encoder_out.shape}")
print(f"decoder_state shape : {decoder_state.shape}")
print(f"output shape        : {output.shape}")
print(f"weights shape       : {weights.shape}")
print(f"\nPesos do 1º token do decoder sobre todos do encoder:")
print(np.round(weights[0, 0, :], 4))
print(f"Soma dos pesos (deve ser ~1.0): {weights[0, 0, :].sum():.6f}")

print("\n" + "=" * 60)
print("TAREFA 3: Loop de Inferência Auto-Regressivo")
print("=" * 60)

steps_before_eos = int(np.random.default_rng().integers(3, 8))
current_sequence = ["<START>"]
sample_rng = np.random.default_rng()

print(f"\nSequência inicial: {current_sequence}")
print(f"(Mock: <EOS> será emitido após {steps_before_eos} token(s))\n")
print("Gerando tokens...\n")

for step in range(20):
    probs = decoder.gerar_prox_token(current_sequence, encoder_out)

    if step >= steps_before_eos:
        probs[:] = 0.0
        probs[1] = 1.0

    next_token_id = int(sample_rng.choice(len(probs), p=probs))
    next_token = decoder.vocab[next_token_id]
    current_sequence.append(next_token)

    print(f"  Passo {step + 1:02d} | token_id={next_token_id:5d} | "
          f"prob={probs[next_token_id]:.4f} | token='{next_token}'")

    if next_token == "<EOS>":
        break

print(f"\nFrase gerada: {' '.join(current_sequence)}")
