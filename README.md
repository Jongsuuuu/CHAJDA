# LakehouseRAG

> 여러 포맷의 비정형 데이터를 대상으로 한 하이브리드 RAG 검색 시스템
> Fuzzy(Regex) 키워드 검색 + FAISS 의미 기반 검색 + Gemini 2.5 Flash

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-latest-green?logo=chainlink)](https://langchain.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?logo=streamlit)](https://streamlit.io/)
[![Gemini](https://img.shields.io/badge/Gemini-2.5%20Flash-yellow?logo=google)](https://deepmind.google/technologies/gemini/)
[![FAISS](https://img.shields.io/badge/FAISS-CPU-lightgrey?logo=meta)](https://faiss.ai/)

---

## 목차

- [프로젝트 개요](#프로젝트-개요)
- [시스템 아키텍처](#시스템-아키텍처)
- [핵심 구현](#핵심-구현)
  - [1. 쿼리 유형 분류와 라우팅](#1-쿼리-유형-분류와-라우팅)
  - [2. MD5 해시 기반 증분 적재](#2-md5-해시-기반-증분-적재)
  - [3. 포맷별 텍스트 추출](#3-포맷별-텍스트-추출)
  - [4. 키워드 검색 (Fuzzy / Regex / BM25)](#4-키워드-검색-fuzzy--regex--bm25)
  - [5. FAISS MMR 검색](#5-faiss-mmr-검색)
  - [6. 시스템 프롬프트](#6-시스템-프롬프트)
  - [7. 대화 메모리](#7-대화-메모리)
  - [8. Streamlit 캐싱](#8-streamlit-캐싱)
- [기술 스택](#기술-스택)
- [설치 및 실행 방법](#설치-및-실행-방법)
- [폴더 구조](#폴더-구조)
- [트러블슈팅](#트러블슈팅)
- [실행 화면](#실행-화면)
- [회고](#회고)
  - [잘 된 점](#잘-된-점)
  - [한계와 개선할 점](#한계와-개선할-점)
- [향후 계획](#향후-계획)

---

## 프로젝트 개요

Google Drive에 넣어 둔 비정형 파일(TXT, PDF, DOCX, XLSX, CSV, JSON, 이미지)을 자연어로 검색할 수 있게 만든 RAG 시스템입니다. 파일에서 텍스트를 추출해 Parquet으로 저장하고, 이 데이터를 대상으로 검색과 답변 생성을 합니다.

검색어가 `\d{3}-\d{4}` 같은 정규식인지, `매출` 같은 단어인지, "지난 분기 매출 현황 알려줘" 같은 문장인지에 따라 잘 맞는 검색 방식이 다릅니다. 그래서 질문이 들어오면 먼저 Gemini로 유형을 나누고, 단어나 정규식이면 Fuzzy/Regex 검색 결과를 FAISS 검색 결과와 합쳐 LLM에 넘깁니다. LLM에게는 근거로 쓴 파일명을 출처로 적게 했고, 화면에는 LLM에 넘긴 문서의 파일 목록을 함께 보여줍니다.

### 주요 기능

| 기능 | 내용 |
|------|------|
| 데이터 적재 | TXT / PDF / DOCX / XLSX / CSV / JSON / 이미지(OCR), MD5 해시로 바뀐 파일만 다시 추출 |
| 검색 | Fuzzy(Regex 분기 포함) + Semantic(FAISS MMR) |
| 임베딩 | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| LLM | Gemini 2.5 Flash (답변 생성 `temperature=0.1`), 최근 6턴 대화 유지 |
| UI | Colab 위젯 UI, Streamlit 앱 (채팅 검색 / 파일 탐색기 / 현황 대시보드) |

---

## 시스템 아키텍처

<img width="1195" height="1545" alt="LakehouseRAG 시스템 아키텍처" src="https://github.com/user-attachments/assets/edc408f2-95da-4841-90f4-cf1432a7bd4d" />

아키텍처 다이어그램은 Claude를 활용해 제작했습니다.

---

## 핵심 구현

### 1. 쿼리 유형 분류와 라우팅

`classify_query()`가 입력을 `regex`, `word`, `sentence` 중 하나로 분류합니다. 분류는 Gemini가 하고, 호출이 실패하거나 세 유형이 아닌 값이 돌아오면 규칙으로 분류합니다.

```python
def classify_query(query: str, llm=None) -> str:
    # LLM이 'regex' | 'word' | 'sentence' 중 하나를 반환
    # 실패하면 특수문자 포함 여부와 단어 수로 분류
```

FAISS 검색은 유형과 상관없이 항상 실행하고, 유형에 따라 키워드 검색을 더합니다.

| 유형 | 예시 | 사용하는 검색 |
|------|------|---------------|
| `regex` | `\d{3}-\d{4}`, `[A-Z]+\d+` | 정규식 매칭 + FAISS |
| `word` | `매출`, `김철수`, `2023년` | Fuzzy + FAISS |
| `sentence` | `지난 분기 매출 현황을 알려줘` | FAISS |

키워드 검색에서 찾은 파일 목록은 `routing_hint`로 만들어 프롬프트에 함께 넣습니다.

---

### 2. MD5 해시 기반 증분 적재

```python
def sync_lakehouse(data_dir, db_path, hash_log_path):
    # 파일별 MD5를 이전 값과 비교해 신규/변경 파일만 텍스트 추출
    # 결과는 structured_lakehouse.parquet에 저장
```

- 파일마다 MD5를 계산해 `file_hash_log.json`에 저장된 이전 값과 비교합니다.
- 해시가 같으면 건너뜁니다. 변경된 파일은 기존 행을 지우고 다시 추출하고, 새 파일은 추출해서 추가합니다.
- 추출 결과는 `file_name`, `extension`, `content`, `path`, `last_modified`, `md5` 컬럼으로 Parquet에 저장합니다.

---

### 3. 포맷별 텍스트 추출

| 포맷 | 라이브러리 | 처리 방식 |
|------|-----------|----------|
| TXT | 내장 `open` | UTF-8, `errors='replace'` |
| PDF | PyMuPDF + pdfplumber | 본문은 PyMuPDF로 읽고, 표는 pdfplumber로 추출해 마크다운 표로 바꾼 뒤 본문 뒤에 붙임 |
| DOCX | python-docx | 단락 텍스트에 표의 각 행을 ` \| `로 이어 붙여 추가 |
| XLSX / XLS | pandas | 모든 시트를 읽고 시트 이름을 머리말로 붙여 문자열로 변환 |
| CSV | pandas | UTF-8로 읽도록 작성했지만 현재는 추출에 실패함 ([한계](#한계와-개선할-점) 참고) |
| JSON | json | `ensure_ascii=False`로 다시 직렬화해 한글 유지 |
| 이미지 (png, jpg, jpeg, bmp, tiff, webp) | EasyOCR (ko, en) | 첫 이미지를 처리할 때 OCR 모델 로드 |

---

### 4. 키워드 검색 (Fuzzy / Regex / BM25)

**Fuzzy**

- 문서를 단어 단위로 나누고, 질의와 가장 비슷한 단어의 점수를 그 문서의 점수로 씁니다.
- 한글이 들어간 질의는 NFD로 자모를 분해한 뒤 `fuzz.ratio`로 비교합니다. 첫 글자가 다르면 점수에 0.7을 곱하고, 45점 이상만 결과에 넣습니다.
- 영문 질의는 `fuzz.ratio`와 `fuzz.token_sort_ratio`의 평균을 쓰고, 첫 글자가 다르면 0.4를 곱합니다. 기준은 55점입니다.
- 분해한 질의 길이가 3 이상이고 질의와 단어 중 한쪽이 다른 쪽에 포함되면 90점, 완전히 같으면 100점을 줍니다.

```python
query_proc = decompose_text(query_clean)  # NFD 자모 분해
score = 100.0 if query_proc == wp else fuzz.ratio(query_proc, wp)
if query_clean[0] != word[0]:
    score *= 0.7  # 첫 글자가 다르면 감점
```

**Regex**

- `fuzzy_search()`는 질의에 `.^$*+?{}[]\|()` 중 하나라도 있으면 정규식으로 컴파일하고, 문서마다 첫 번째 매칭을 찾습니다.
- 컴파일에 실패하면 일반 Fuzzy 검색으로 넘어갑니다.

**BM25**

- 노트북의 `BM25Retriever`와 `app.py`의 `bm25_search()`로 구현했습니다. 파일 단위 문서를 공백 기준으로 토큰화하고 `BM25Okapi`로 점수를 계산해 상위 10개를 반환합니다.
- 현재 라우팅(`ask()`, Streamlit 채팅)에는 연결하지 않았습니다. 노트북에서 `engine.hybrid_search(query)`를 직접 호출하면 BM25와 Fuzzy 결과를 함께 확인할 수 있습니다.

---

### 5. FAISS MMR 검색

```python
retriever = vectorstore.as_retriever(
    search_type='mmr',
    search_kwargs={'k': 20, 'fetch_k': 40}
)
```

문서는 `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)`로 나눠 FAISS에 넣습니다. 검색은 MMR 방식이라, 유사도 상위 40개 후보 중에서 질의와의 관련성과 이미 고른 청크와의 차이를 함께 고려해 20개를 고릅니다. 한 파일의 비슷한 청크가 반복해서 뽑히는 것을 줄이려고 이 방식을 선택했습니다.

---

### 6. 시스템 프롬프트

```
1. [문서 파악] 제공된 문서 목록과 각 파일의 주제를 파악
2. [근거 추출] 질문과 관련된 핵심 내용을 정확히 찾아냄
3. [종합 분석] 여러 문서 정보를 교차 검증하고 종합
4. [답변 구성] 명확하고 구조적인 답변 작성
5. [출처 명시] 답변에 사용한 파일명을 출처로 표기
```

이 단계를 따르도록 지시하고, 규칙으로는 문서에 없는 내용을 추측하지 않기, 표와 수치는 표로 정리하기, 한국어로 답하기를 넣었습니다. `{routing_hint}`에는 키워드 검색에서 찾은 파일명이, `{context}`에는 검색된 문서가 들어갑니다.

---

### 7. 대화 메모리

```python
@dataclass
class ConversationMemory:
    max_turns: int = 6   # 최근 6턴(12개 메시지)만 유지
    history: deque = field(default_factory=deque)
```

노트북에서는 `deque`에 대화를 쌓다가 12개를 넘으면 오래된 메시지부터 버립니다. 그래서 대화가 길어져도 프롬프트에 들어가는 대화 기록의 길이가 일정합니다. Streamlit 앱에서는 `st.session_state.chat_history`의 마지막 12개 메시지를 잘라서 사용합니다.

---

### 8. Streamlit 캐싱

```python
@st.cache_resource  # get_embeddings(), get_ocr(), get_vectorstore()
@st.cache_data      # load_lakehouse()
```

임베딩 모델, OCR 리더, FAISS 인덱스는 `@st.cache_resource`로 한 번만 만들고 모든 세션이 공유합니다. 레이크하우스 동기화 결과는 `@st.cache_data`로 캐싱합니다. 사이드바의 "데이터 새로고침" 버튼을 누르면 `st.cache_data.clear()`와 `st.cache_resource.clear()`로 캐시를 모두 비운 뒤 앱을 다시 실행합니다.

---

## 기술 스택

### Core
![Gemini](https://img.shields.io/badge/Gemini%202.5%20Flash-4285F4?style=flat-square&logo=google&logoColor=white)
![MiniLM](https://img.shields.io/badge/MiniLM%20Multilingual-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![FAISS](https://img.shields.io/badge/FAISS%20CPU-0467DF?style=flat-square&logo=meta&logoColor=white)
![BM25](https://img.shields.io/badge/rank__bm25-B45309?style=flat-square&logoColor=white)
![thefuzz](https://img.shields.io/badge/thefuzz-1a1a1a?style=flat-square&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)

### 데이터 처리
![PyMuPDF](https://img.shields.io/badge/PyMuPDF-B91C1C?style=flat-square&logoColor=white)
![pdfplumber](https://img.shields.io/badge/pdfplumber-2b6cb0?style=flat-square&logoColor=white)
![python-docx](https://img.shields.io/badge/python--docx-3730A3?style=flat-square&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![openpyxl](https://img.shields.io/badge/openpyxl-15803D?style=flat-square&logoColor=white)
![EasyOCR](https://img.shields.io/badge/EasyOCR-C05621?style=flat-square&logoColor=white)
![Parquet](https://img.shields.io/badge/Apache%20Parquet-374151?style=flat-square&logo=apacheparquet&logoColor=white)

### UI & 인프라
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![ipywidgets](https://img.shields.io/badge/ipywidgets-374151?style=flat-square&logo=jupyter&logoColor=white)
![Cloudflare](https://img.shields.io/badge/Cloudflare%20Tunnel-F38020?style=flat-square&logo=cloudflare&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=black)
![Drive](https://img.shields.io/badge/Google%20Drive-0F9D58?style=flat-square&logo=googledrive&logoColor=white)

---

## 설치 및 실행 방법

### 1. 사전 준비

Google Drive에 아래처럼 폴더를 만듭니다. 경로는 노트북과 `app.py`에 고정되어 있습니다.

```
/content/drive/MyDrive/
└── DATA_LAKEHOUSE/
    ├── DATA/          ← 검색할 파일을 넣는 폴더
    │   ├── 보고서.pdf
    │   ├── 데이터.xlsx
    │   ├── 문서.docx
    │   └── ...
    └── api_key.txt    ← Google API 키
```

`api_key.txt`는 아래 형식으로 작성합니다. 코드가 `=` 뒤의 값을 그대로 키로 읽기 때문에 따옴표 없이 키만 적어야 합니다.

```
GOOGLE_API_KEY = AIzaSy...your_key_here...
```

API 키는 [Google AI Studio](https://aistudio.google.com)에서 발급받을 수 있습니다.

---

### 2. 노트북 실행

Colab에서 `LakehouseRAG.ipynb`를 열고 위에서부터 차례로 실행합니다. 패키지는 ① 셀 기준으로 설치하며, 저장소의 `requirement.txt`는 아직 노트북과 맞춰 두지 않았습니다.

**① 패키지 설치**
```python
!pip install -q \
    langchain langchain-community langchain-google-genai langchain-huggingface \
    faiss-cpu sentence-transformers \
    rank_bm25 thefuzz python-Levenshtein \
    pymupdf pdfplumber python-docx openpyxl \
    easyocr pillow \
    pandas pyarrow \
    streamlit pyngrok \
    google-generativeai

!pip install -q langchain-classic
```

**② Google Drive 마운트 및 API 키 로드**
```python
from google.colab import drive
drive.mount('/content/drive')
# 같은 셀에서 api_key.txt를 읽어 GOOGLE_API_KEY 환경변수에 저장
```

**③, ④ 모듈 정의**
- ③ 데이터 수집 모듈 (`extract_text_from_file`, `sync_lakehouse` 등)
- ④ 검색 엔진 모듈 (`fuzzy_search`, `BM25Retriever`, `build_vector_db`, `LakehouseEngine` 등)

**⑤, ⑥ 적재 및 엔진 초기화**
- ⑤ `sync_lakehouse()`로 DATA 폴더를 스캔하고 Parquet에 저장
- ⑥ `LakehouseEngine` 생성 (FAISS 인덱스를 불러오거나 새로 빌드)

**⑦ Colab 위젯 UI**
```
# 검색어 입력 후 엔터 또는 [검색] 버튼
# [대화 초기화] 버튼으로 대화 기록 삭제
# 'q', 'exit', 'quit' 입력 시 종료
```

---

### 3. Streamlit 앱 실행 (선택)

⑧번 셀(`%%writefile app.py`)을 실행하면 `/content/app.py`가 만들어집니다. 저장소의 `app.py`와 같은 파일입니다. 그다음 ⑨번 셀들을 실행합니다.

```bash
# 기존 프로세스 종료
!pkill -f streamlit
!pkill -f cloudflared

# Streamlit 백그라운드 실행
!nohup streamlit run app.py \
  --server.port 8501 \
  --server.headless true \
  --server.enableCORS false \
  --server.enableXsrfProtection false \
  > streamlit.log 2>&1 &

# Cloudflare 터널 실행
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
!chmod +x cloudflared
!nohup ./cloudflared tunnel --url http://localhost:8501 > tunnel.log 2>&1 &
```

```python
# 접속 URL 확인 (5초 대기 후 2초 간격으로 최대 10번 확인)
import time
time.sleep(5)

!for i in {1..10}; do \
  url=$(grep -Eo "https://[^ ]+trycloudflare\.com" tunnel.log | head -n 1); \
  if [ -n "$url" ]; then echo "LAKEHOUSE: $url"; break; fi; \
  sleep 2; \
done
```

출력된 `trycloudflare.com` 주소로 접속하면 Streamlit 앱이 열립니다.

---

## 폴더 구조

**저장소**
```
LakeHouseRAG/
├── DATA/                  # 샘플 데이터 (csv, json, pdf, docx, xlsx, txt, png)
├── LakehouseRAG.ipynb     # 전체 파이프라인 노트북
├── app.py                 # Streamlit 앱 (노트북 ⑧번 셀과 동일)
├── api_key.txt            # API 키 파일 템플릿
└── requirement.txt
```

**실행 시 (Google Drive / Colab 런타임)**
```
[Google Drive] /content/drive/MyDrive/DATA_LAKEHOUSE/
├── DATA/                            # 검색 대상 원본 파일
├── api_key.txt                      # GOOGLE_API_KEY = AIzaSy...
├── file_hash_log.json               # 파일별 MD5 기록 (첫 실행 시 생성)
└── structured_lakehouse.parquet     # 추출한 텍스트 DB (첫 실행 시 생성)

[Colab 런타임] /content/             # 런타임이 끝나면 사라짐
├── app.py                           # ⑧번 셀 실행 시 생성
└── faiss_index_db/                  # FAISS 인덱스
```

샘플 데이터는 뉴스 기사를 제외하면 모두 가상의 문서입니다.

---

## 트러블슈팅

### 1. 한글 오타에 Fuzzy 검색이 약했던 문제

**문제:** `fuzz.ratio`는 문자 단위로 비교하는데, 완성형 한글은 한 음절이 한 문자입니다. 그래서 `데이터`와 `데이타`처럼 모음 하나만 달라도 음절 전체가 다른 문자로 계산되어 점수가 예상보다 낮게 나왔습니다.

**해결:** 비교하기 전에 `unicodedata.normalize('NFD', text)`로 초성, 중성, 종성을 분리했습니다. 다만 자모 단위로 비교하면 전혀 다른 단어의 점수도 함께 올라가는 경우가 있어서, 첫 글자가 다르면 0.7을 곱해 감점했습니다.

```python
query_proc = decompose_text(query_clean)  # NFD 자모 분해
if query_clean[0] != word[0]:
    score *= 0.7
```

---

### 2. PDF 표 데이터가 뭉개지는 문제

**문제:** PyMuPDF의 `get_text()`로 표가 있는 PDF를 읽으면 셀 값이 한 줄씩 나열되고 행과 열의 구분이 사라졌습니다. 재무제표처럼 표가 많은 문서에서는 어떤 숫자가 어떤 항목의 값인지 알 수 없었습니다.

**해결:** 본문은 PyMuPDF로 읽고, 표는 `pdfplumber`의 `extract_tables()`로 따로 추출해 마크다운 표로 바꾼 뒤 `[PDF 표 데이터]` 아래에 붙였습니다.

```python
doc = fitz.open(file_path)
body = '\n'.join(page.get_text() for page in doc)  # 본문
tables = extract_pdf_tables(file_path)             # pdfplumber → 마크다운 표
text = body
if tables.strip():
    text += '\n\n[PDF 표 데이터]\n' + tables
```

---

### 3. 실행할 때마다 FAISS 인덱스를 새로 빌드하는 문제

**문제:** 노트북을 다시 실행할 때마다 전체 문서를 임베딩하면, 문서가 늘어날수록 기다리는 시간이 길어집니다.

**해결:** 노트북의 `build_vector_db()`는 인덱스 폴더가 이미 있고 현재 레이크하우스의 파일별 MD5가 `file_hash_log.json`과 같으면 저장된 인덱스를 불러옵니다. Streamlit 앱에서는 `get_vectorstore()`가 앱을 시작할 때 한 번 빌드하고, 이후에는 `@st.cache_resource`로 메모리에 올려 둔 인덱스를 사용합니다.

```python
if os.path.exists(faiss_dir) and current_meta == old_meta:
    return FAISS.load_local(faiss_dir, embeddings, allow_dangerous_deserialization=True)
# 그 외에는 새로 빌드한 뒤 save_local
```

다만 이 비교가 파일 변경을 제대로 감지하지 못하는 문제가 남아 있습니다. 자세한 내용은 [한계와 개선할 점](#한계와-개선할-점)에 적었습니다.

---

### 4. Gemini 호출이 실패하면 분류 단계에서 멈추는 문제

**문제:** 쿼리 분류를 Gemini에만 맡기면, Rate Limit이나 네트워크 오류가 났을 때 검색 단계로 넘어가지 못합니다.

**해결:** 분류 호출을 `try-except`로 감싸고, 실패하거나 응답이 세 유형 중 하나가 아니면 규칙으로 분류하게 했습니다.

```python
try:
    response = llm.invoke(classify_prompt)
    result = response.content.strip().lower()
    if result in ('regex', 'word', 'sentence'):
        return result
except Exception:
    pass
# fallback: 규칙 기반
if any(c in query for c in r'.^$*+?{}[]\\|()'):
    return 'regex'
if len(query.strip().split()) == 1:
    return 'word'
return 'sentence'
```

답변 생성에도 Gemini를 쓰기 때문에, API 자체를 쓸 수 없는 상황이라면 답변은 받을 수 없습니다.

---

### 5. 이미지가 없어도 OCR 모델을 로드하는 문제

**문제:** EasyOCR은 `ko`, `en` 모델을 올리는 데 시간과 메모리가 꽤 듭니다. 미리 초기화해 두면 이미지가 하나도 없는 데이터에서도 매번 모델을 로드하게 됩니다.

**해결:** 전역 변수에 리더를 담아 두고, 첫 이미지를 처리할 때 한 번만 만들도록 했습니다. Streamlit 앱에서는 `@st.cache_resource`를 붙인 `get_ocr()`로 같은 효과를 냈습니다.

```python
_ocr_reader = None
def get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        _ocr_reader = easyocr.Reader(['ko', 'en'], gpu=False)
    return _ocr_reader
```

---

### 6. Streamlit에서 대화 기록이 사라지는 문제

**문제:** Streamlit은 입력이 있을 때마다 스크립트를 처음부터 다시 실행하기 때문에, 일반 변수에 저장한 대화 기록이 매번 초기화됐습니다.

**해결:** 대화 기록을 `st.session_state.chat_history`에 저장하고, LLM에는 마지막 12개 메시지만 넘기도록 했습니다.

```python
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
window = st.session_state.chat_history[-12:]
```

---

### 7. 같은 내용이 컨텍스트에 여러 번 들어가는 문제

**문제:** Fuzzy/Regex 결과와 FAISS 결과를 그대로 합치면 같은 파일의 같은 내용이 중복으로 들어가, 다른 문서가 들어갈 자리를 차지합니다.

**해결:** 결과를 합칠 때 `(파일명, 내용 앞 100자)`를 키로 삼아 중복을 걸렀습니다.

```python
seen = set()
all_docs = []
for doc in extra_docs + semantic_docs:
    key = (doc.metadata.get('file_name', ''), doc.page_content[:100])
    if key not in seen:
        seen.add(key)
        all_docs.append(doc)
```

다만 키워드 검색 결과는 매칭 위치 앞뒤 80자를 잘라 낸 스니펫이고 FAISS 결과는 청크라서, 둘의 앞 100자가 같아 걸러지는 경우는 많지 않습니다.

---

## 실행 화면

### 채팅 검색
<img width="696" height="734" alt="채팅 검색 화면" src="https://github.com/user-attachments/assets/a89888c5-4989-4b6f-9a2b-77ebe1be333a" />

### 파일 탐색기
<img width="685" height="708" alt="파일 탐색기 화면" src="https://github.com/user-attachments/assets/95415310-4b77-4a60-a1c2-1b24fbbd1d98" />

### 현황 대시보드
<img width="703" height="707" alt="현황 대시보드 화면" src="https://github.com/user-attachments/assets/5da4d585-d0e6-456a-81d5-19f749bc9a81" />

---

## 회고

### 성과

**질의 유형별 라우팅.** 정규식, 단어, 문장을 한 입력창에서 받을 수 있게 만든 점이 가장 쓸모 있었습니다. 예를 들어 `\d{3}-\d{4}`를 입력하면 전화번호 형태가 들어 있는 파일을 바로 찾고, 문장으로 물어보면 의미 기반 검색 결과로 답을 만듭니다.

**MD5 증분 적재.** 파일 하나만 바꿨을 때 그 파일만 다시 추출하기 때문에, OCR이나 PDF 표 추출처럼 오래 걸리는 작업을 매번 반복하지 않아도 됩니다.

**PDF 이중 추출.** 표를 마크다운으로 따로 붙이면서 항목과 값의 대응 관계가 텍스트에 남게 됐습니다. 덕분에 재무제표 수치를 묻는 질문에도 LLM이 표 내용을 근거로 답할 수 있습니다.

### 한계와 개선할 점

**BM25를 라우팅에 연결하지 못했습니다.** BM25 검색기는 구현했지만 아직 실제 검색 흐름에 넣지 않아서, 지금은 `word` 쿼리도 Fuzzy와 FAISS만 사용합니다. 또 공백 기준으로 토큰화하기 때문에 `매출이`처럼 조사가 붙은 단어는 `매출`과 다른 토큰이 됩니다. 연결할 때는 한국어 형태소 분석기 같은 토크나이저도 함께 바꾸는 게 좋겠습니다.

**CSV 파일이 추출되지 않습니다.** `pd.read_csv()`에 pandas에는 없는 `errors='replace'` 인자를 넘기고 있어서 TypeError가 납니다. 예외 처리로 프로그램은 멈추지 않지만, CSV 파일은 내용 대신 `[추출 오류: ...]` 문구로 저장됩니다. `encoding_errors='replace'`로 바꾸면 해결됩니다.

**FAISS 인덱스의 변경 감지와 저장 위치.** `sync_lakehouse()`가 해시 로그를 먼저 새 값으로 저장합니다. 그래서 이어서 실행되는 `build_vector_db()`에서는 비교 결과가 항상 같다고 나오고, 같은 런타임 안에서 파일을 바꾼 뒤 다시 실행해도 예전 인덱스를 불러옵니다. 반대로 인덱스는 Colab 로컬(`/content/`)에 저장되기 때문에 런타임을 재시작하면 처음부터 다시 빌드해야 합니다. 인덱스를 만들 때 쓴 MD5 목록을 인덱스 폴더에 따로 저장해 비교하고, 인덱스는 Drive나 Pinecone, Weaviate 같은 벡터 DB에 두면 두 문제를 함께 해결할 수 있습니다.

**삭제된 파일을 반영하지 않습니다.** DATA 폴더에서 파일을 지워도 Parquet과 해시 로그에는 그대로 남아 검색 대상에 계속 포함됩니다.

**Streamlit에서 현재 질문이 두 번 들어갑니다.** 질문을 `chat_history`에 먼저 추가한 뒤 마지막 12개를 잘라 넘깁니다. 그래서 현재 질문이 대화 기록과 `{input}` 양쪽에 들어갑니다. 대화 기록을 질문 추가 전에 잘라 두면 해결됩니다.

**청크 분할과 임베딩 길이.** `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)`를 모든 포맷에 똑같이 적용하고 있습니다. PDF는 페이지, DOCX는 단락, 표는 행 단위로 나누는 식으로 포맷별로 다르게 자르면 더 나을 것 같습니다. 또 임베딩 모델의 최대 입력 길이가 128토큰이라, 1000자 청크는 뒷부분이 임베딩에 반영되지 않습니다.

**LLM 호출 횟수.** 질문 하나에 분류와 답변 생성으로 Gemini를 두 번 호출합니다. 분류를 로컬 경량 모델로 바꾸거나 한 번의 호출로 합치면 비용을 줄일 수 있습니다.

**이미지 처리.** 이미지는 OCR로 텍스트만 추출하기 때문에 차트나 다이어그램의 내용은 거의 읽지 못합니다. Gemini Vision 같은 멀티모달 모델을 붙여 볼 생각입니다.

---

## 향후 계획

| 단계 | 계획 | 내용 |
|------|------|------|
| 단기 | 버그 수정 | CSV 추출 오류와 FAISS 변경 감지 수정, BM25 라우팅 연결 |
| 단기 | 인덱스 영구 저장 | FAISS 인덱스를 Drive에 저장하거나 Chroma DB로 교체 |
| 단기 | Re-Ranking | Cross-Encoder로 검색 결과를 다시 정렬한 뒤 LLM에 전달 |
| 중기 | 멀티모달 | Gemini Vision으로 차트·도표 이미지도 검색 대상에 포함 |
| 중기 | 스트리밍 응답 | Gemini 스트리밍과 `st.write_stream`으로 답변을 생성되는 대로 출력 |
| 장기 | 에이전트 분석 | LangChain Agent와 Python REPL로 데이터를 직접 계산·시각화 |
| 장기 | API 서버 | FastAPI로 감싸서 다른 서비스와 연동 |
