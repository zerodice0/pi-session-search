# HANDOFF: pi-session-search

개발을 중간에 멈췄습니다. 이 문서는 이어받는 세션을 위한 현황입니다. 이 문서는 새 세션이 일을 시작한 뒤 지워도 됩니다.

## 방향 변경 (먼저 읽을 것)

임베딩 클라이언트를 `embedding.ts` 복사본으로 두지 않기로 했습니다.

- 별도 확장 `pi-embedding-gemma2`가 pi 프로세스마다 클라이언트 하나를 두고 `pi.events`로 API를 제공합니다.
- 이 확장은 실행 시점에 이벤트로 그 API를 찾고, 없으면 단어 검색만 합니다.
- 지금 저장소의 `embedding.ts`는 pi-autolearn 원본을 바이트 그대로 복사한 것(pi-team의 복사본과 sha1 `b9d8fc9f352cba4be000618a277e8a78db988928`이 같습니다)이며, 그 API가 준비되면 지울 대상입니다. 고치지 마세요.
- 현재 코드가 `embedding.ts`를 쓰는 곳은 `indexer.ts`(`embedDocuments`, `tryLockFile`, `LockFile`)와 `search.ts`(`embedQueries`, `embeddingStatus`, `embeddingStatusLine`, `loadEmbeddingConfig`)입니다. API가 준비되면 이 호출을 이벤트로 찾은 API로 바꿉니다. API가 없으면 `search.ts`는 이미 단어 검색으로 답하고 `indexer.ts`는 벡터 만들기만 건너뛰면 됩니다. 단, `tryLockFile`은 임베딩과 무관한 잠금 도우미이므로 API로 옮겨지지 않습니다. `embedding.ts`를 지울 때 이 함수를 `indexer.ts` 안으로 옮길지 정해야 합니다.
- `embedding.json` 설정 읽기도 같은 파일에 들어 있으므로, API가 설정과 서버 상태를 알려 주는지 `pi-embedding-gemma2` 쪽 명세로 확인해야 합니다.

## 구조 (파일별 역할)

| 파일 | 역할 |
| --- | --- |
| `index.ts` | pi와 연결. `session_search` 도구 등록, `session_start`에서 백그라운드 색인 시작(하위 에이전트 자식 `PI_SUBAGENT_CHILD=1`은 시작하지 않음), `session_shutdown`에서 중지. 도구 실행 때 `kick()`으로 색인을 재촉. 환경 변수 `PI_SESSION_SEARCH_START_DELAY_MS`(테스트용). |
| `extract.ts` | 세션 파일 한 줄씩 `SessionParser.feed` → `finish`로 조각 만들기. 턴 = 사용자 메시지 + `parentId` 트리에서 그 아래 응답과 도구 줄. compaction·branch_summary는 별도 조각. 1,600자 기준 분할. 조각 id = 종류와 공백 정리한 소문자 본문의 sha256 앞 16자. |
| `lexical.ts` | 토크나이저(식별자는 통째로+부분, 한글은 음절 2-gram, 7자리 이상 16진수는 접두어 매칭)와 증분 BM25. |
| `store.ts` | 디스크 형식(`<agent dir>/cache/session-search/`의 `chunks.jsonl`, `vectors.bin`, `meta.json`, `state.json`, `writer.lock`)과 쓰기 함수, 메모리 판독기 `Store`(증분 읽기, 세대 번호로 재적재, 의미 검색 브루트포스). |
| `indexer.ts` | 세션 파일 목록(`subagent-artifacts` 제외), `indexSessions`(새·변경 파일, 2분 안정화 대기, 해시 중복 제거), `embedPending`(2개씩 요청, 대화 조각 먼저·도구 줄만 든 조각 나중), 쓰기 잠금, `runPass`, `createBackground`(2분 주기). |
| `search.ts` | `searchSessions`: 질의 임베딩과 색인 읽기를 동시에 시작, 가중 RRF(상수 60, 식별자가 있는 질의는 단어 가중치 2.5), 턴당 결과 하나, 스니펫, 단어 검색 대체와 이유. |
| `embedding.ts` | 공용 임베딩 클라이언트 복사본(위 「방향 변경」 참고). |
| `scripts/index-all.ts`, `scripts/query.ts` | 한 agent dir의 세션 전체 색인과 질의 지연 측정. `PI_CODING_AGENT_DIR`을 따름. |
| `tests/` | bun 테스트 5개 파일, 지어낸 세션 빌더(`helpers.ts`), 가짜 임베딩 서버(`fake-embed-server.ts`). |

설계 결정(저장 방식을 pi-autolearn의 JSON 캐시 대신 추가만 하는 줄 단위·이진 파일로 한 이유, 잠금 방식 등)은 README에 적었습니다.

## 끝난 것

- 위 모든 파일의 구현과 README(한국어).
- 테스트 40개 통과(`bun test`, 약 2초), `npm run typecheck` 통과. 마지막 확인은 구현 직후이며, 이후 바꾼 것은 README와 HANDOFF뿐입니다.
- 이 MacBook의 실제 세션 전체에 대한 단어 색인(임베딩 제외) 1회.

## 안 끝난 것

- 실제 세션 전체의 벡터 만들기: 22,737조각 중 1,998개만 만들고 중단했습니다. 따라서 의미 검색의 실제 품질은 확인하지 못했습니다.
- 완료 조건의 검증 질의(의미 질의 2개, 정확 일치 질의 2개, 잘못된 url일 때의 단어 검색)는 실제 데이터로 돌리지 못했습니다. 다만 `18765`와 `embedding.ts`를 단어 검색으로 돌려 본 결과 관련 세션이 상위에 나왔고(벡터가 없던 상태), 잘못된 url 동작은 단위 테스트만 통과했습니다.
- `pi -e <경로>`나 `pi --mode rpc --no-session`으로 실제 pi에 불러 보는 검증을 하지 않았습니다. `typebox`와 `@earendil-works/pi-coding-agent`의 실제 로드 여부는 미확인입니다.
- 질의 지연 측정(하이브리드)은 못 했습니다.
- GitHub 저장소(`zerodice0/pi-session-search`, public)는 이미 만들었고, 이 문서가 든 커밋까지 rogallyx 체크아웃에서 push했습니다. 이후 커밋은 rogallyx 체크아웃에서 `git push origin main`으로 올립니다.
- 의미 검색 점수에 최소 코사인 기준을 두지 않았습니다(실제 데이터를 보고 정할 일).

## 측정한 수치 (이 MacBook, 실제 세션, 2026-12-09)

- 세션 파일 651개(프로젝트 폴더 바로 아래 115개 + 하위 에이전트 실행 세션 536개, 합계 약 1.4GB). `subagent-artifacts`의 `*_transcript.jsonl` 541개는 제외.
- 단어 색인 1회(임베딩 제외, 스로틀 없음): 6.7초, 조각 22,737개, `chunks.jsonl` 53.7MB, `state.json` 185KB. 조각 중 대화 텍스트가 든 턴 6,864개, 요약 4,423개, 도구 줄만 든 턴 조각 11,450개.
- 조각 길이: 중앙값 1,420자, 90퍼센타일 1,577자, 최대 1,890자.
- 문서 임베딩 처리량: 2개씩 요청에서 약 6조각/초(서버 부하 평균 13~16 상황). 전체 22,737조각이면 약 1시간입니다. 대화·요약 조각(11.3천 개)만 먼저 하면 약 30분. 벡터 파일은 조각당 3,076바이트이므로 전체 약 70MB.
- 읽는 쪽: 첫 검색에서 색인을 메모리에 올리는 데 약 2.8초(bun), 힙 약 180MB. 이후 단어 검색 질의는 약 100ms. 토큰화 약 1.3~2초와 BM25 추가 약 1초가 대부분입니다. pi 프로세스 여럿이 각자 검색하면 프로세스마다 이만큼 씁니다.
- 임시 색인(조각 22,737개, 벡터 1,998개)이 `~/.cache/pi-session-search-verify/agent/cache/session-search/`에 남아 있습니다(이 MacBook, 이어받는 세션에서는 쓸 수 없는 기기입니다). 같은 데이터가 필요하면 `bun scripts/index-all.ts --no-embed`를 다시 돌리면 7초면 됩니다.

## 알게 된 함정

- `sessions/` 아래 `.jsonl`은 세 종류입니다: 프로젝트 폴더 바로 아래의 세션, `<project>/<ts>_<부모 세션 id>/<run id>/run-0/session.jsonl`(하위 에이전트 실행 세션, 서로 비슷한 긴 프롬프트가 많음), `<project>/subagent-artifacts/*_transcript.jsonl`(다른 형식의 같은 실행 기록, 제외). 폴더 바로 아래에 `.pi-subagents-fork-cleanup` 같은 파일도 있습니다.
- 한 세션 파일에서 전체 텍스트의 대부분은 도구 줄입니다. 도구 줄만 든 조각이 절반이라 임베딩 비용이 큽니다. 지금은 뒤로 미룰 뿐 건너뛰지는 않으니, 건너뛸지는 실제 질의 결과를 보고 정하세요.
- 서버 한도: 문서 임베딩 요청은 2개씩이라야 다른 세션의 질의가 밀리지 않는다는 요구가 있습니다(`EMBED_BATCH`). 서버가 MPS이고 다른 작업이 겹치면 느립니다.
- `tsconfig.json`은 pi-autolearn과 같고 `erasableSyntaxOnly`가 켜져 있어 생성자 매개변수 프로퍼티(`constructor(private x)`)를 쓸 수 없습니다.
- macOS의 `sed -i`는 `-i ''`가 필요합니다. 스크립트 수정에는 python을 썼습니다.
- 검증용 agent dir은 `sessions`를 실제 세션 폴더로 가리키는 심볼릭 링크로 만들어서, 결과의 세션 파일 경로에 그 심볼릭 링크 경로가 나옵니다. 실제 사용에서는 해당 없습니다.
- 임베딩 서버를 다른 작업자가 교체하는 중이었습니다. 서버가 잠깐 끊길 수 있으며, `embedding.ts`는 끊김 뒤 5분 동안 서버를 부르지 않습니다.
- 공개 저장소이므로 코드·테스트·문서·커밋 메시지에 회사 이름, 사내 vault 이름, 개인 경로, 호스트 이름, 실제 세션 내용을 넣지 마세요(검증 때 출력된 경로는 이 저장소에 옮기지 않았습니다).

## 다음 할 일

1. `pi-embedding-gemma2`의 `pi.events` API 명세를 확인하고, `embedding.ts` 호출 지점(위 「방향 변경」)을 이벤트로 찾은 API로 바꾼 뒤 `embedding.ts`를 지웁니다. API가 없을 때 단어 검색만 하는 경로의 테스트를 유지합니다. 가짜 임베딩 서버 대신 가짜 API 제공자로 테스트를 바꿉니다.
2. 실제 세션 전체의 벡터를 만들고, 완료 조건의 검증 질의를 돌립니다. 의미 질의 2개(예: "임베딩 서버를 기기마다 띄우지 않기로 한 이유"), 정확 일치 질의 2개(포트 번호 `18765`, 파일명), 잘못된 url일 때의 단어 검색. 첫 색인 시간, 색인 크기, 질의 지연을 같이 측정합니다.
3. 실제 pi에 `pi -e <경로>` 또는 `pi --mode rpc --no-session`으로 한 번 불러 `session_search`가 등록되고 백그라운드 색인이 도는지 확인합니다. 어느 기기의 `settings.json`에도 등록하지 마세요(배포는 사용자 결정 뒤).
4. 질의 결과를 보고 RRF 가중치(2.5), 최소 코사인 기준, 도구 줄만 든 조각의 임베딩 여부를 정합니다.
5. 첫 검색의 메모리 적재 시간(약 2.8초)과 프로세스당 힙(약 180MB)이 문제이면 BM25 구조를 줄입니다(예: 타입 배열, 디스크 위의 색인).
6. 끝나면 `git push origin main`으로 GitHub에 올리고 rogallyx 체크아웃과 같은 커밋인지 확인합니다.
