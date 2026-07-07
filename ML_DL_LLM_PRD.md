# Curatio 머신러닝 + 딥러닝 + LLM PRD

**문서 유형**: Product Requirements Document  
**작성일**: 2026-07-06  
**프로젝트 루트**: `C:\AIproject\project\ML_DL_LLM`  
**제품명**: Curatio  
**핵심 한 줄**: 사용자가 회화 이미지를 업로드하거나 분위기 키워드를 선택하면 벡터 검색으로 유사 작품을 추천하고, LLM과 RAG로 큐레이터형 작품 해설을 제공하는 미술 감상 보조 서비스

---

## 1. 배경과 문제 정의

미술 작품 데이터는 이미지, 작품명, 작가명, 제작연도, 재료/기법, 설명문, 소장처 링크처럼 서로 다른 형태의 정보를 함께 가진다. 사용자는 특정 이미지와 비슷한 작품을 찾고 싶거나, 비슷한 분위기의 작품을 탐색하고 싶거나, 검색 결과를 미술관 큐레이터처럼 자연스럽게 해설받고 싶어 한다.

현재 프로젝트는 이 문제를 세 가지 기술 축으로 풀고 있다.

- **머신러닝/벡터 검색**: ChromaDB에 저장된 작품 특징 벡터를 사용해 유사 작품과 분위기 기반 추천을 제공한다.
- **딥러닝/멀티모달 임베딩**: 이미지 특징 벡터와 CLIP 임베딩을 활용해 업로드 이미지와 가까운 작품 후보를 찾는다.
- **LLM/RAG**: MMCA/SeMA 소장품 메타데이터와 설명문을 검색 근거로 사용하고, Ollama 기반 Gemma 모델이 한국어 큐레이션 문장을 생성한다.

이 PRD는 프로젝트 안의 코드, 노트북, 모델, 데이터셋, ChromaDB 산출물을 기준으로 Curatio의 제품 요구사항과 현재 구현 상태를 정리한다.

---

## 2. 소스 추적성

| 구분 | 파일/폴더 | PRD 반영 내용 |
|---|---|---|
| Streamlit 통합 앱 | `curatio.py` | 이미지 검색, 분위기 추천, RAG/외부 검색/LLM 해설 흐름 |
| 추천 모듈 | `mood_recommender.py` | ChromaDB `feature_vectors` 컬렉션 기반 유사도 검색, 분위기 키워드별 사조 centroid 추천 |
| 벡터스토어 노트북 | `vectorstore.ipynb`, `vectorstore_v2.ipynb` | 작품 이미지 특징 벡터 추출, ChromaDB 저장, Kaggle/로컬 경로 대응, zip export |
| 이미지 유사도 노트북 | `similarity_recommender.ipynb` | CLIP ViT-B/32 기반 Google Drive 이미지 뱅크 유사도 검색, `museum_art_image` 인덱스 생성 설계 |
| RAG 노트북 | `rag_docent.ipynb`, `rag-docent.ipynb` | MMCA/SeMA 데이터 병합, 텍스트 ChromaDB 생성, CLIP top-1 후보, Gemma 큐레이터 해설 |
| 설정 파일 | `config.txt` | Kaggle/로컬 경로, Ollama URL, Gemma 모델명, RAG/이미지 인덱스 경로, Streamlit Cloud 배포 설정 |
| 공공 미술 데이터 | `dataset/SeMA_art_dataset.csv`, `dataset/MMCA_art_dataset.xlsx` | 소장품 메타데이터, 설명문, 이미지 URL, 텍스트 RAG 근거 데이터 |
| 벡터 DB | `chroma_db`, `chroma_store.zip` | `feature_vectors` 42,500개, 128차원 작품 특징 벡터와 배포용 압축 산출물 |

---

## 3. 제품 목표

### 3.1 사용자 목표

- 사용자는 업로드한 이미지와 시각적으로 유사한 작품을 top-k로 추천받을 수 있다.
- 사용자는 분위기 키워드를 선택해 해당 감성과 가까운 작품을 탐색할 수 있다.
- 사용자는 추천/검색 결과를 작품명, 작가, 제작 정보, 사조적 특징, 검색 근거를 포함한 한국어 큐레이션 문장으로 확인할 수 있다.

### 3.2 비즈니스/프로젝트 목표

- 노트북 산출물을 Streamlit 기반 단일 앱으로 통합한다.
- 추천, RAG, LLM을 하나의 사용자 흐름으로 연결한다.
- 인덱스와 벡터스토어 산출물의 경로 차이를 흡수하여 로컬, Kaggle, Streamlit Cloud 환경에서 실행 가능하게 한다.
- 미술 데이터 기반 AI 서비스의 데모 수준 완성도를 확보한다.

### 3.3 비목표

- 작가 인증, 진품 판별, 저작권 검증, 가격 추정
- 사용자 계정, 결제, 관리자 CMS, 운영 로그 대시보드
- LLM이 검색 근거 없이 작품 정보를 단정하는 기능

---

## 4. 현재 구현 상태

### 4.1 Streamlit 앱

`curatio.py`는 `Curatio`라는 Streamlit 앱을 구성한다. 이 PRD는 이미지 검색, 분위기 추천, RAG/LLM 큐레이션에 해당하는 다음 2개 사용자 기능을 대상으로 한다.

| 탭 | 구현 상태 | 설명 |
|---|---:|---|
| 이미지로 회화 찾기 | 부분 구현 | CLIP 기반 `museum_art_image` ChromaDB가 있으면 이미지 유사도 검색과 Gemma 해설 제공 |
| 분위기로 회화 찾기 | 구현됨 | `feature_vectors` 컬렉션의 사조별 centroid를 사용해 분위기 키워드 기반 추천 |

앱 실행 로그(`streamlit_curatio.out.log`)에는 Streamlit 서버가 `http://localhost:8501`에서 실행된 기록이 있다.

### 4.2 머신러닝/벡터 추천

현재 `chroma_db/chroma.sqlite3`에는 다음 컬렉션이 존재한다.

| 컬렉션 | 개수 | 차원 | 용도 |
|---|---:|---:|---|
| `feature_vectors` | 42,500 | 128 | WikiArt 작품 이미지 특징 벡터 기반 유사도/분위기 추천 |

`mood_recommender.py`는 분위기 키워드를 미술 사조 그룹에 매핑하고, 해당 사조 벡터들의 centroid를 구해 top-k 작품을 추천한다.

기본 분위기 키워드는 다음과 같다.

- 화려하고 극적인 분위기
- 여백의 미와 차분함
- 자연스럽고 일상적인 느낌
- 신비롭고 장식적인 패턴
- 성스럽고 경건한 느낌
- 고전적이고 균형 잡힌 분위기
- 강렬하고 감정적인 표현
- 원초적이고 투박한 에너지

### 4.3 LLM/RAG

RAG 관련 구현은 다음 요소로 구성된다.

- 텍스트 임베딩 모델: `sentence-transformers/distiluse-base-multilingual-cased-v2`
- 이미지 임베딩 모델: `sentence-transformers/clip-ViT-B-32`
- LLM: Ollama API의 `gemma4:e2b`
- 텍스트 벡터스토어 후보 컬렉션: `museum_art_text`
- 이미지 벡터스토어 후보 컬렉션: `museum_art_image`
- 외부 검색 보강: DuckDuckGo API/HTML fallback
- LLM fallback: Ollama 호출 실패 시 규칙 기반 설명문 생성

현재 파일 상태 기준으로 확인한 주의점은 다음과 같다.

- `chroma_db/chroma (1).sqlite3`에는 `museum_art_text` 컬렉션 6,299개, 512차원 텍스트 임베딩이 존재한다.
- 그러나 앱의 기본 RAG 경로인 `chroma_db/text_index/chroma.sqlite3`는 컬렉션이 비어 있다.
- `chroma_db/image_index` 폴더는 현재 로컬에 존재하지 않는다.
- `config.txt`의 `IMAGE_RAG_ARCHIVE_URL`과 `PUBLIC_IMAGE_BASE_URL`은 빈 값이다.

따라서 현재 PRD 기준 운영 상태는 다음처럼 정의한다.

| 기능 | 현재 상태 | 완료 조건 |
|---|---|---|
| 텍스트 RAG | 산출물 일부 존재, 앱 기본 경로와 불일치 | `museum_art_text` 컬렉션을 `chroma_db/text_index` 또는 `model/rag_model`에 재배치/재생성 |
| 이미지 RAG | 노트북 구현 존재, 앱 기본 인덱스 미존재 | `similarity_recommender.ipynb` 실행 후 `chroma_db/image_index`에 `museum_art_image` 생성 |
| LLM 해설 | 앱 코드 구현됨 | Ollama `gemma4:e2b` 실행 및 RAG 인덱스 연결 |

---

## 5. 데이터 요구사항

### 5.1 WikiArt 이미지 데이터

`feature_vectors` 추천과 이미지 유사도 검색의 기반 데이터다.

- 전체 규모: 42,500개 이미지 벡터 확인
- 추천 대상: 13개 사조 검색 클래스

검색/추천 대상 클래스는 다음과 같다.

`Academic_Art`, `Art_Nouveau`, `Baroque`, `Expressionism`, `Japanese_Art`, `Neoclassicism`, `Primitivism`, `Realism`, `Renaissance`, `Rococo`, `Romanticism`, `Symbolism`, `Western_Medieval`

주의: 현재 `curatio.py`의 `CLASS_LABELS_KO`에서 `Expressionism`이 "인상주의"로 표기되어 있다. 실제 미술사 용어 기준으로는 "표현주의"가 적절하므로 정정 검토가 필요하다.

### 5.2 SeMA 데이터

`dataset/SeMA_art_dataset.csv`

- 인코딩: CP949
- 크기: 6,167행 x 10열
- 주요 컬럼: `부문`, `수집연도`, `작품명(국문)`, `작품명(영문)`, `작품규격`, `제작년도`, `재료/기법`, `작가명`, `메인이미지`, `썸네일이미지`
- 용도: 텍스트 RAG, 이미지 URL 메타데이터, 작품 후보 설명 근거

### 5.3 MMCA 데이터

`dataset/MMCA_art_dataset.xlsx`

- 크기: 109행 x 15열
- 주요 컬럼: `대표부문`, `관리번호`, `작가명(국문)`, `작가명(영문)`, `작품명(국문)`, `작품명(영문)`, `제작연도`, `재료/기법(국문)`, `규격`, `설명문(국문)`, `이미지`
- 용도: 텍스트 RAG, 큐레이션 해설의 고품질 설명문 근거

### 5.4 데이터 정규화 요구사항

- SeMA와 MMCA의 컬럼명을 RAG용 표준 스키마로 정규화해야 한다.
- 작품명, 작가명, 제작연도, 재료/기법, 규격, 설명문, 이미지 소스, 데이터 출처를 보존해야 한다.
- 빈 설명문은 메타데이터 기반 fallback 설명문으로 보강할 수 있어야 한다.
- 이미지 URL, Google Drive 썸네일, 로컬 파일 경로를 모두 처리할 수 있어야 한다.
- CSV 인코딩은 `utf-8-sig`, `cp949`, `euc-kr` 순으로 fallback 처리해야 한다.

---

## 6. 기능 요구사항

### FR-1. 이미지 기반 유사 작품 추천

사용자는 업로드 이미지와 시각적으로 유사한 작품을 top-k로 조회할 수 있어야 한다.

수용 기준:

- `sentence-transformers/clip-ViT-B-32`로 업로드 이미지를 임베딩한다.
- `museum_art_image` ChromaDB 컬렉션을 조회한다.
- 추천 결과는 작품 이미지, 작품명, 작가명, 부문, 파일명, 유사도를 포함한다.
- top-k는 3개에서 20개 사이에서 선택할 수 있다.
- 이미지 인덱스가 없으면 `similarity_recommender.ipynb` 실행 안내와 확인 경로를 표시한다.

### FR-2. 분위기 기반 작품 추천

사용자는 미리 정의된 분위기 키워드를 선택해 유사 작품을 추천받을 수 있어야 한다.

수용 기준:

- 분위기 키워드는 하나 이상의 사조에 매핑된다.
- 매핑된 사조의 저장 벡터 평균을 query vector로 사용한다.
- `feature_vectors` 컬렉션에서 cosine 거리 기반 top-k 결과를 반환한다.
- 추천 카드는 이미지, 사조명, 한국어 라벨을 표시한다.
- 추천 결과 클릭 시 LLM 해설 dialog를 열 수 있어야 한다.

### FR-3. 텍스트 RAG 검색

LLM 설명 생성 전에 소장품 텍스트 벡터스토어에서 관련 작품 설명을 검색해야 한다.

수용 기준:

- `museum_art_text` 컬렉션을 우선 조회한다.
- 검색 query는 이미지 검색 후보, 분위기 추천 결과, 작품 메타데이터를 조합한다.
- 검색 결과는 중복 문서를 제거하고 관련도 점수를 표시한다.
- RAG context는 최대 2,400자로 제한한다.
- RAG 인덱스가 비어 있으면 외부 검색과 fallback 설명으로 이어진다.

### FR-4. LLM 큐레이션 생성

LLM은 검색 근거를 바탕으로 한국어 큐레이션 문장을 생성해야 한다.

수용 기준:

- Ollama base URL 기본값은 `http://localhost:11434`이다.
- 기본 모델명은 `gemma4:e2b`이다.
- 프롬프트는 업로드 파일명을 작품명으로 사용하지 말라고 명시한다.
- 출력은 다음 순서를 지킨다.
  1. 작품명
  2. 작가와 제작 정보
  3. 사조와 시각적 특징
  4. CLIP 이미지 검색 및 RAG 검색으로 확인한 내용
  5. 외부 검색으로 보강한 내용
  6. 종합 큐레이션
- Ollama 호출 실패 시 규칙 기반 fallback 설명문을 제공한다.

### FR-5. 외부 검색 보강

RAG 근거가 부족하거나 작품 후보를 보강해야 할 때 외부 검색을 사용할 수 있어야 한다.

수용 기준:

- DuckDuckGo instant answer API를 우선 사용한다.
- API 결과가 없으면 DuckDuckGo HTML 검색 결과를 파싱한다.
- 외부 검색 context는 최대 1,600자로 제한한다.
- 검색 결과는 LLM context에 보강 근거로만 사용하며, 단정적 사실로 표시하지 않는다.

### FR-6. 설정 및 배포

앱은 로컬, Kaggle, Streamlit Cloud 환경 차이를 설정으로 흡수해야 한다.

수용 기준:

- `config.txt`, 환경변수, `st.secrets` 순서로 설정을 읽을 수 있다.
- ChromaDB archive URL이 있으면 런타임 cache에 다운로드하고 압축 해제한다.
- 공개 이미지 base URL이 있으면 `relative_path`를 공개 이미지 URL로 변환한다.
- ChromaDB 경로와 이미지/RAG 인덱스가 없을 때 사용자에게 복구 방법을 안내한다.

---

## 7. 비기능 요구사항

| 항목 | 요구사항 |
|---|---|
| 응답성 | 벡터 검색은 인덱스 로드 후 3초 이내, LLM 해설은 fallback 포함 120초 이내 응답을 목표로 한다. |
| 안정성 | 임베딩 모델, ChromaDB, Ollama, 외부 검색 중 일부가 실패해도 앱 전체가 중단되지 않고 fallback 안내를 제공해야 한다. |
| 재현성 | 데이터셋 버전, ChromaDB 컬렉션명, embedding 모델명, RAG 생성 절차를 문서화한다. |
| 설명 가능성 | 추천 유사도, RAG 후보, 외부 검색 사용 여부를 사용자에게 표시한다. |
| 보안 | 업로드 이미지는 세션 내 추론용으로만 사용하며 별도 저장하지 않는다. |
| 저작권 | 외부 이미지와 소장품 이미지는 원본 소스 URL/메타데이터를 유지하고, 배포 시 공개 가능 여부를 검토한다. |
| 국제화 | UI 기본 언어는 한국어이며, 클래스명은 영문 원본과 한국어 라벨을 함께 보존한다. |

---

## 8. 성공 지표

### 8.1 검색/추천 지표

| 지표 | 현재 | MVP 목표 | 개선 목표 |
|---|---:|---:|---:|
| 분위기 추천 벡터 커버리지 | 42,500개 | 40,000개 이상 | 42,500개 유지 |
| 텍스트 RAG 컬렉션 | 현재 앱 기본 경로 비어 있음 | 6,000개 이상 연결 | 정기 재빌드 |
| 이미지 RAG 컬렉션 | 현재 로컬 미존재 | 40,000개 내외 연결 | 공개 URL/썸네일 95% 이상 |

### 8.2 제품 지표

| 지표 | MVP 목표 |
|---|---:|
| 이미지 업로드 후 결과 표시 성공률 | 95% 이상 |
| LLM fallback 없이 해설 생성 성공률 | 80% 이상 |
| 추천 카드 이미지 표시율 | 90% 이상 |
| 사용자가 결과를 이해했다고 평가한 비율 | 80% 이상 |
| 치명적 앱 오류 없이 10회 연속 데모 성공 | 필수 |

---

## 9. 주요 사용자 흐름

### 9.1 이미지 검색 및 LLM 해설 흐름

1. 사용자가 검색할 이미지를 업로드한다.
2. CLIP 모델이 이미지 임베딩을 생성한다.
3. `museum_art_image` 컬렉션에서 유사 작품 top-k를 조회한다.
4. top-1 후보의 메타데이터를 텍스트 RAG query에 사용한다.
5. `museum_art_text` 컬렉션과 외부 검색에서 근거 context를 만든다.
6. Gemma가 작품명, 작가, 사조, 검색 근거, 종합 큐레이션을 생성한다.
7. 앱이 해설 패널과 유사 작품 갤러리를 표시한다.

### 9.2 분위기 추천 흐름

1. 사용자가 분위기 키워드를 선택한다.
2. 키워드에 매핑된 사조들의 특징 벡터 centroid를 계산한다.
3. `feature_vectors` 컬렉션에서 가까운 작품 top-k를 조회한다.
4. 앱이 추천 작품 카드를 표시한다.
5. 사용자가 카드를 클릭하면 해당 추천 결과를 기반으로 LLM 해설 dialog를 표시한다.

---

## 10. 릴리스 계획

### M0. 현재 산출물 정리

- `ML_DL_LLM_PRD.md` 작성
- 실제 데이터, ChromaDB 컬렉션, RAG 인덱스 상태 기록
- 텍스트 RAG와 이미지 RAG의 현재 연결 상태 분리

### M1. RAG 인덱스 연결 안정화

- `museum_art_text` 컬렉션을 앱 기본 경로인 `chroma_db/text_index` 또는 `model/rag_model`에 재생성
- `similarity_recommender.ipynb`를 실행해 `chroma_db/image_index`에 `museum_art_image` 생성
- `config.txt`의 `RAG_MODEL_DIRECTORY`, `IMAGE_RAG_DIRECTORY`, `IMAGE_RAG_ARCHIVE_URL` 정리

### M2. Streamlit 통합 검증

- 이미지 검색과 분위기 추천 흐름을 로컬에서 수동 테스트
- ChromaDB 미존재, Ollama 미실행 상태의 오류 메시지 점검
- 추천 카드 이미지 표시율 확인

### M3. 품질 개선

- `Expressionism` 한국어 라벨 정정
- LLM 출력의 근거 표시와 hallucination 방지 문구 강화
- 추천 결과의 사용자 만족도 및 RAG 해설 사실성 평가 도입

### M4. 배포 준비

- Streamlit Cloud용 이미지 인덱스 archive URL 설정
- 공개 이미지 base URL 또는 Google Drive thumbnail 정책 확정
- requirements 고정 버전 정리
- README에 실행 명령, Ollama 준비 절차, 인덱스 재빌드 절차 추가

---

## 11. 리스크와 대응

| 리스크 | 영향 | 대응 |
|---|---|---|
| 텍스트 RAG DB 경로 불일치 | LLM 설명 근거 부족 | `museum_art_text`를 앱 기본 경로에 재생성하거나 config 경로 수정 |
| 이미지 RAG 인덱스 미존재 | 이미지로 회화 찾기 탭 비활성 | `similarity_recommender.ipynb` 실행 후 `chroma_db/image_index` 생성 |
| LLM hallucination | 잘못된 작품명/작가명 제시 | 파일명을 작품명으로 쓰지 않도록 prompt 유지, RAG 근거 없으면 확인 불가 표시 |
| 외부 이미지 URL 만료 | 추천 카드 이미지 미표시 | Google Drive thumbnail, public base URL, 로컬 fallback 순으로 처리 |
| 공공데이터 인코딩 문제 | 데이터 로드 실패 | CSV encoding fallback 로직 유지 |
| 저작권/소장처 정책 | 배포 제한 | 이미지 원본 저장을 최소화하고 링크/썸네일 사용 정책 검토 |

---

## 12. 오픈 이슈

- `chroma_db/chroma (1).sqlite3`의 `museum_art_text` 컬렉션을 앱 기본 경로로 옮길지, `config.txt`를 해당 DB 구조에 맞출지 결정해야 한다.
- `chroma_db/image_index`가 없으므로 이미지 검색 탭은 현재 로컬에서 완전 동작하지 않을 가능성이 높다.
- `similarity_recommender.ipynb`의 Google Drive 이미지 뱅크 접근 권한과 API 인증 방식을 배포 환경에서도 보장해야 한다.
- `gemma4:e2b` 모델명이 실제 Ollama 환경에 존재하는지 확인해야 한다.
- Streamlit Cloud 배포 시 42,500개 이미지 원본을 포함하지 않을 전략이 필요하다.

---

## 13. 실행 및 검증 체크리스트

### 로컬 앱 실행

```powershell
streamlit run curatio.py
```

### 필수 사전 조건

- Python 패키지 설치: `requirements.txt`
- 추천 벡터 DB 존재: `chroma_db/chroma.sqlite3`
- Ollama 서버 실행: `http://localhost:11434`
- Ollama 모델 준비: `gemma4:e2b`

### MVP 완료 체크

- [ ] 분위기로 회화 찾기 탭에서 키워드 선택 후 추천 카드가 표시된다.
- [ ] 텍스트 RAG 컬렉션이 앱 기본 경로에서 로드된다.
- [ ] 이미지 RAG 컬렉션이 앱 기본 경로에서 로드된다.
- [ ] 이미지로 회화 찾기 탭에서 유사 작품과 LLM 해설이 표시된다.
- [ ] Ollama가 꺼져 있어도 fallback 설명문이 표시된다.
- [ ] 추천 이미지가 로컬 경로, public URL, Google Drive thumbnail 중 하나로 표시된다.

---

## 14. 결론

Curatio는 현재 42,500개 작품 특징 벡터 기반 추천 기능을 갖춘 상태이며, Streamlit 앱에서 분위기 추천은 제품 흐름으로 구현되어 있다. 이미지 검색과 LLM/RAG 기능도 코드와 노트북 수준에서는 설계가 구체적이지만, 현재 로컬 파일 상태에서는 텍스트 RAG 기본 경로와 이미지 RAG 인덱스가 완전히 연결되어 있지 않다.

따라서 다음 개발 우선순위는 RAG 산출물 경로 정리, 이미지 인덱스 재생성, Ollama 실행 검증, UI 통합 테스트다. 이 네 가지가 완료되면 Curatio는 머신러닝 추천, 멀티모달 이미지 검색, LLM 큐레이션을 연결한 미술 감상 AI MVP로 시연 가능한 수준에 도달한다.
