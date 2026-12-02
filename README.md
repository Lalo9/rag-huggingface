# 🤖 Mini-RAG com HuggingFace

> Aplicação de RAG (Retrieval-Augmented Generation) em Python, com busca semântica e geração de respostas a partir de uma base de conhecimento própria.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Sentence-Transformers](https://img.shields.io/badge/Sentence--Transformers-2D6CDF?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

Você faz uma pergunta, o sistema busca os trechos mais relevantes numa base de conhecimento (embeddings + similaridade de cosseno) e entrega esses trechos a um LLM pequeno como contexto, para que ele responda apenas com base nos documentos, sem precisar re-treinar o modelo.

> 📚 Atividade de Laboratório #10 – HuggingFace | Tópico escolhido: RAG

---

## ❓ O Problema

| Problema | Descrição |
|---|---|
| Conhecimento congelado | O modelo só sabe o que viu no treino |
| Alucinações | Sem a informação, o modelo tende a inventar uma resposta convincente |
| Dados privados | Manuais, políticas e documentos internos não podem ser usados para treinar um modelo público |

---

## ✨ Funcionalidades

- Base de conhecimento simples em uma lista de documentos (fácil de trocar pelos seus próprios textos)
- Geração de embeddings multilíngues com `sentence-transformers`
- Busca dos top-k trechos mais parecidos por similaridade de cosseno
- Geração da resposta com um LLM da HuggingFace via `pipeline()`
- Prompt restritivo: responde só com o contexto e diz que não sabe quando a informação não existe
- Roda no Google Colab (CPU ou GPU T4)

---

## 📦 Estrutura do Projeto

```
rag-huggingface/
├── Projeto_LLM_Agents_HuggingFace.ipynb   ← Notebook com o código executável
├── slides_rag_huggingface.pdf             ← Apresentação (3 slides)
└── README.md                              ← Este arquivo
```

### Estrutura do notebook

| Seção | O que faz |
|---|---|
| 1. Base de conhecimento | Lista `documentos` com os textos de exemplo |
| 2. Embeddings e busca | Gera os vetores e define a função `buscar()` |
| 3. Geração com LLM | Carrega o `pipeline` e define a função `responder()` |
| 4. Testes | Roda perguntas dentro e fora da base |

---

## 🚀 Como Rodar

### Opção 1: Google Colab (recomendada)

1. Abra o notebook no [Google Colab](https://colab.research.google.com) (menu **Arquivo → Fazer upload de notebook**).
2. Execute as células em ordem. A primeira instala as dependências.

> 💡 Na primeira execução, os modelos são baixados da HuggingFace, o que pode levar alguns minutos.

### Opção 2: Localmente

**Pré-requisitos**

- Python 3.10 ou superior
- Conexão com a internet (para baixar os modelos)

**1. Clone o repositório**

```bash
git clone https://github.com/SEU_USUARIO/rag-huggingface.git
cd rag-huggingface
```

**2. Instale as dependências**

```bash
pip install transformers sentence-transformers torch jupyter
```

**3. Abra o notebook**

```bash
jupyter notebook
```

Execute as células em ordem e, quando os modelos terminarem de carregar, teste com:

```python
responder("O que é RAG?")
```

---

## 🔄 Como Funciona

```
┌──────────────┐   ┌────────────┐   ┌──────────────────┐   ┌─────────────────────┐   ┌─────────┐
│  Pergunta    │──▶│ Embedding  │──▶│ Busca top-k      │──▶│ Prompt              │──▶│  LLM    │
│  do usuário  │   │ texto→vetor│   │ (cosseno)        │   │ pergunta + contexto │   │ resposta│
└──────────────┘   └────────────┘   └──────────────────┘   └─────────────────────┘   └─────────┘
```

### Modelos HuggingFace utilizados

| Etapa | Modelo | Biblioteca |
|---|---|---|
| Embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | sentence-transformers |
| Geração | `Qwen/Qwen2.5-0.5B-Instruct` | transformers (`pipeline`) |

---

## 🧪 Perguntas para Testar

| Pergunta | Esperado |
|---|---|
| "O que é RAG?" | Explica RAG com base nos documentos |
| "O que é alucinação?" | Responde com o trecho sobre alucinação |
| "Para que serve o FAISS?" | Responde com o trecho sobre bancos vetoriais |
| "Quem ganhou a Copa de 2014?" | Fora da base: deve dizer que não sabe |

Para testar com suas perguntas: `responder("sua pergunta aqui")`.

---

## 🧠 Decisões de Projeto

| Decisão | Motivo |
|---|---|
| RAG em vez de fine-tuning | Não é preciso re-treinar o modelo para ele usar documentos novos |
| Embeddings multilíngues | O modelo escolhido entende português, que é a língua da base e das perguntas |
| Similaridade de cosseno | Métrica padrão para comparar embeddings; a busca devolve os k trechos mais próximos da pergunta |
| Prompt restritivo | O sistema instrui o LLM a usar só o contexto e a admitir quando não sabe, reduzindo alucinações |
| Geração determinística (`do_sample=False`) | Respostas reproduzíveis |
| LLM pequeno (0.5B) | Roda em CPU no Colab, ao custo de respostas menos elaboradas |

---

## ⚠️ Limitações Conhecidas

- A base de conhecimento é pequena e fixa no código; não há leitura de arquivos externos
- Não há chunking (divisão de textos longos em trechos); cada documento é uma frase curta
- Não há limiar mínimo de similaridade: a busca sempre devolve os k mais próximos, mesmo que irrelevantes
- Os vetores ficam em memória; não há banco vetorial (FAISS, ChromaDB)
- Não há avaliação automática com perguntas de referência
- O LLM de 0.5B pode errar mesmo com o contexto correto

---

## 🔭 Próximos Passos

- [ ] Usar FAISS ou ChromaDB para armazenar os vetores
- [ ] Adicionar chunking com sobreposição e limiar de relevância
- [ ] Incluir um reranker e avaliação com perguntas de referência
- [ ] Testar um LLM maior (por exemplo, Qwen2.5-1.5B-Instruct)

---

## 👨‍💻 Autores

- Nattan Lopes Antoniacci
- Lucas Aguiar da Silva
- Felipe Castillo

---

## 📚 Referências

- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [Sentence-Transformers](https://www.sbert.net)
- [Modelo de embeddings](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
- [Modelo gerador](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- Lewis et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- Ferramentas de IA usadas como apoio no desenvolvimento: Claude (Anthropic)

---

> **Status:** o notebook está completo e funcional. Em evolução: banco vetorial, chunking e avaliação automática.
>
> ⚠️ **Aviso:** projeto didático, com foco no aprendizado de RAG e dos modelos da HuggingFace. Não é recomendado para uso em produção sem melhorias de recuperação e avaliação.
