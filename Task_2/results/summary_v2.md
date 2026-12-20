Model: google_genai:gemini-3.5-flash-lite | 5 questions per type | seed 1 | tag: v2

| type | n | agent | baseline |
|---|---|---|---|
| inference | 5 | 100% | 60% |
| comparison | 5 | 100% | 80% |
| temporal | 5 | 40% | 40% |
| null | 5 | 100% | 100% |
| ALL | 20 | 85% | 70% |

**agent**: avg searches 3.2 | answers with all citations real 100% | quotes verified 39/47 | false refusals on answerable questions 1/15
**baseline**: avg searches 1.0 | answers with all citations real 100% | quotes verified 25/39 | false refusals on answerable questions 4/15

**agent** wrong answers on answerable questions: 3 | evidence NOT fully retrieved (retrieval problem): 0 | all evidence retrieved but still wrong (reasoning problem): 3
**baseline** wrong answers on answerable questions: 6 | evidence NOT fully retrieved (retrieval problem): 2 | all evidence retrieved but still wrong (reasoning problem): 4
