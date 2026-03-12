# Transformer Decoder: Implementação do Forward Pass

Implementação do **Decoder do Transformer** inspirada no paper *"Attention Is All You Need"* (Vaswani et al., 2017), feita só com NumPy — sem PyTorch nem TensorFlow.

Disciplina: Tópicos em Inteligência Artificial – 2026.1
Professor: Prof. Dimmy Magalhães — iCEV

## A fórmula da atenção

```
Attention(Q, K, V) = softmax((Q . K^T) / sqrt(d_k)) . V
```

No decoder, a atenção é aplicada em dois momentos distintos:

- **Masked Self-Attention** — o decoder só pode "ver" tokens anteriores, nunca os futuros. Isso é garantido pela máscara causal.
- **Cross-Attention** — o decoder usa sua própria representação como Q e a saída do encoder como K e V, ligando as duas partes do modelo.

## A máscara causal

```
M[i, j] = 0     se j <= i   (posição passada ou presente)
M[i, j] = -inf  se j >  i   (posição futura)
```

Ao somar a máscara aos scores antes do softmax, as posições futuras recebem probabilidade 0 — o modelo não vê o que ainda não foi gerado.

## Explicação do código

### `decoder.py`

O código é organizado em uma única classe `TransformerDecoder`.

**`calcular_softmax`** — Função auxiliar fora da classe. Subtrai o valor máximo antes de aplicar `exp` (evita overflow numérico) e divide pelo somatório para obter probabilidades que somam 1.

**`__init__`** — Recebe as dimensões do modelo e a semente. Cria o vocabulário fictício com tokens especiais `<START>` e `<EOS>`, e inicializa as matrizes de peso: `peso_q`, `peso_k`, `peso_v` para a atenção e `peso_vocab` para a projeção final sobre o vocabulário.

**`criar_mascara_causal`** — Gera a máscara triangular inferior de shape `[tam_seq, tam_seq]`: zeros na diagonal e abaixo, `-inf` acima. Usada para impedir que cada posição acesse tokens futuros.

**`demo_mascara_causal`** — Demonstração da Tarefa 1: cria Q e K aleatórios, aplica a máscara causal e exibe os pesos de atenção após o softmax — confirmando que as posições futuras resultam em 0.0.

**`atencao_cruzada`** — Implementa a atenção cruzada entre encoder e decoder. O decoder fornece Q e o encoder fornece K e V. Calcula scores com `Q @ K^T / sqrt(dim_modelo)`, aplica softmax e multiplica por V. Retorna o tensor de saída e os pesos de atenção.

**`demo_atencao_cruzada`** — Demonstração da Tarefa 2: cria tensores fictícios para encoder e decoder, executa o cross-attention e exibe os shapes e os pesos do primeiro token do decoder sobre toda a sequência do encoder.

**`gerar_prox_token`** — Simula um passo do decoder: gera embeddings fictícios para a sequência atual, aplica cross-attention com a saída do encoder, pega o vetor do último token, projeta sobre o vocabulário com `peso_vocab` e retorna as probabilidades via softmax.

**`gerar`** — Loop de inferência auto-regressivo (Tarefa 3): começa com `["<START>"]` e a cada passo gera o próximo token com `gerar_prox_token`, acumulando a sequência até emitir `<EOS>` ou atingir `max_passos`.

## Como rodar

```bash
pip install numpy
python main.py
```

A saída mostra a máscara causal, os shapes e pesos do cross-attention, e o loop de geração token a token até o `<EOS>`.

## Componentes implementados

- **Softmax** — com subtração do máximo para estabilidade numérica
- **Máscara Causal (Look-Ahead Mask)** — triângulo superior preenchido com `-inf`
- **Cross-Attention** — `softmax(Q K^T / sqrt(d_k)) V` cruzando encoder e decoder
- **Projeção sobre vocabulário** — transformação linear de `dim_modelo` para `TAM_VOCAB`
- **Loop Auto-Regressivo** — geração token a token com parada em `<EOS>`

## Hiperparâmetros

| Parâmetro     | Valor usado | Paper original |
|---------------|-------------|----------------|
| `dim_modelo`  | 512         | 512            |
| `TAM_VOCAB`   | 10 000      | —              |
| `max_passos`  | 20          | —              |

## Arquivos

| Arquivo       | O que tem |
|---------------|-----------|
| `decoder.py`  | Classe `TransformerDecoder` com toda a implementação |
| `main.py`     | Chama a classe e executa as três tarefas do laboratório |
| `README.md`   | Documentação do projeto |

## Referências

- Vaswani et al., *"Attention Is All You Need"*, NeurIPS 2017.
- [The Illustrated Transformer — Jay Alammar](https://jalammar.github.io/illustrated-transformer/)

*(Usei o Claude para organizar e escrever este README, para entender a lógica interna de cada função — como o cross-attention conecta encoder e decoder e como o loop auto-regressivo funciona passo a passo — e para me orientar na estruturação da classe `TransformerDecoder`: quais métodos criar, o que cada um deveria receber e retornar, e como separar a lógica de demonstração da lógica de inferência. O `main.py` também foi escrito com auxílio do Claude, especificamente para estruturar a exibição dos valores intermediários do decoder — shapes, pesos de atenção e o loop de geração token a token.)*
