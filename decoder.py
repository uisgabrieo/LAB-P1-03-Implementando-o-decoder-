import numpy as np

def calcular_softmax(vetor):
    vec_desloc = vetor - np.max(vetor, axis=-1, keepdims=True)
    exps = np.exp(vec_desloc)
    soma_exps = np.sum(exps, axis=-1, keepdims=True)
    return exps / soma_exps

class TransformerDecoder:

    TAM_VOCAB = 10_000

    def __init__(self, dim_modelo=512, semente=42):
        self.dim_modelo = dim_modelo

        self.vocab = [f"texto {i}" for i in range(self.TAM_VOCAB)]
        self.vocab[0] = "<START>"
        self.vocab[1] = "<EOS>"

        gerador = np.random.default_rng(semente)
        self.peso_q    = gerador.standard_normal((dim_modelo, dim_modelo)) * 0.01
        self.peso_k    = gerador.standard_normal((dim_modelo, dim_modelo)) * 0.01
        self.peso_v    = gerador.standard_normal((dim_modelo, dim_modelo)) * 0.01
        self.peso_vocab = gerador.standard_normal((dim_modelo, self.TAM_VOCAB)) * 0.01

        self._gerador = np.random.default_rng(semente + 1)

    @staticmethod
    def criar_mascara_causal(tam_seq):
        mascara = np.tril(np.zeros((tam_seq, tam_seq))) + np.triu(
            np.full((tam_seq, tam_seq), -np.inf), k=1
        )
        return mascara

    def demo_mascara_causal(self, tam_seq=5, dim_k=8):
        gerador = np.random.default_rng(42)
        Q = gerador.standard_normal((tam_seq, dim_k))
        K = gerador.standard_normal((tam_seq, dim_k))

        pontuacoes = Q @ K.T / np.sqrt(dim_k)
        mascara = self.criar_mascara_causal(tam_seq)
        return calcular_softmax(pontuacoes + mascara)

    def atencao_cruzada(self, saida_enc, estado_dec):
        Q = estado_dec @ self.peso_q
        K = saida_enc  @ self.peso_k
        V = saida_enc  @ self.peso_v

        pontuacoes = Q @ K.transpose(0, 2, 1) / np.sqrt(self.dim_modelo)
        pesos = calcular_softmax(pontuacoes)
        saida = pesos @ V

        return saida, pesos

    def demo_atencao_cruzada(self, tam_lote=1, tam_seq_fonte=10, tam_seq_alvo=4):
        gerador = np.random.default_rng(0)
        saida_enc  = gerador.standard_normal((tam_lote, tam_seq_fonte, self.dim_modelo))
        estado_dec = gerador.standard_normal((tam_lote, tam_seq_alvo, self.dim_modelo))

        self.atencao_cruzada(saida_enc, estado_dec)

        return saida_enc

    def gerar_prox_token(self, seq_atual, saida_enc):
        emb_tokens = self._gerador.standard_normal((1, len(seq_atual), self.dim_modelo))

        saida_dec, _ = self.atencao_cruzada(saida_enc, emb_tokens)

        ultimo_vec = saida_dec[0, -1, :]
        logitos = ultimo_vec @ self.peso_vocab
        return calcular_softmax(logitos)

    def gerar(self, saida_enc, max_passos=20, passos_eos=None):
        if passos_eos is None:
            passos_eos = int(np.random.default_rng(99).integers(3, 8))

        seq_atual = ["<START>"]

        for passo in range(max_passos):
            probs = self.gerar_prox_token(seq_atual, saida_enc)

            if passo >= passos_eos:
                probs[:] = 0.0
                probs[1] = 1.0

            id_token = int(np.argmax(probs))
            prox_token = self.vocab[id_token]
            seq_atual.append(prox_token)

            if prox_token == "<EOS>":
                break

        return seq_atual


if __name__ == "__main__":
    dec = TransformerDecoder(dim_modelo=512, semente=42)

    dec.demo_mascara_causal(tam_seq=5, dim_k=8)

    saida_enc = dec.demo_atencao_cruzada(tam_lote=1, tam_seq_fonte=10, tam_seq_alvo=4)

    dec.gerar(saida_enc, max_passos=20)
