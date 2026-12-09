# Chitraarth_cohort_week9_minigradedproject2

**DivaSampark by IIT Roorkee Week 9 Graded Mini Project**
**Submission by Chitraarth Bhardwaj, " Chitraarth_cohort_week9_minigradedproject2
** **"**

Default Term graded mini project submission by Chitraarth Bhardwaj, the files are uploaded under the folders and core folders to be checked are:
a. data
b. corpus

Here is the overall view of the reflections from execution and judgements:

# MP2 Reflection

**Corpus:** provided Sherlock Holmes corpus (5 story summaries), chunked into 73 chunks (12 / 13 / 13 / 16 / 19 per story).

## What worked

Honestly, the section-aware chunking worked better than I expected. Instead of cutting text every N characters, I grouped paragraphs under their section headers ("The Hydraulic Press", "The Coining Operation" etc.), kept chunks around 500 chars with an 80 char overlap, and added "Story title — Section" in front of each chunk before embedding. Because of this, every citation comes with a proper story + section label and nothing looks random.

The best proof was my hardest question, q5 (Colonel Stark's cover story for the hydraulic press and what it was really used for). It needs two different sections, and both came back in the top 3: "The Hydraulic Press" (score 0.574) and "The Coining Operation" (0.453). Facts matched 4/4. q3 (Blue Carbuncle accomplice) also got 3/3. Source-match was 2/2 on the predefined questions and 3/3 on mine.

Second thing that worked: I asked something totally outside the corpus ("Who is Doctor Vom Doom and why is he collecting avengers?"). The model did not make up any story, it simply said the excerpts have no info about this. So the "use ONLY the excerpts" system prompt is doing its job.

## What didn't work

q4 (where Irene Adler kept the photograph and how Holmes made her reveal it) got only 1/4 facts with the default k=3. When I printed the citations, only one section showed up: "Irene Adler Wins" (0.658). Since I dedupe citations by (source, section), this means all 3 retrieved chunks looked like they came from the same section, and the answer just said she kept it as a safeguard against the King. The chunks with the real answer ("The Smoke and Fire Plan" and "The Execution", where the sliding panel above the bell-pull is) never made it into the top 3. When I tried k=5, both of them came in (0.585 and 0.560) and the answer finally said "sliding panel above the bell-pull". So the problem was retrieval crowding, not the LLM.

Smaller issues I noticed:
- For the Vom Doom question, the answer correctly said "not found", but it still showed 3 citations with scores of only about 0.257-0.259. Those citations are useless and a bit misleading.
- The predefined questions got 2/5 and 3/6 facts. I did not dig into every miss, but the fact check is an exact substring match, so some of these may just be paraphrasing (for example a long phrase like "wanted for murder, theft, smashing and forgery"). I have not verified this, so I'm treating it as a guess only.

## What I'd change

If I had another few hours:
1. Make retrieval less repetitive: either k=5, or cap how many chunks can come from the same section so that different sections get a chance. Tradeoff is more context going to gpt-4o-mini, so slightly more cost and maybe more noise.
2. Add a minimum score cutoff, so out-of-corpus questions don't show random citations. I only have two data points (about 0.26 for the out-of-corpus question vs 0.45-0.57 for q5), so I would need to test many more questions before picking a number.
3. Try hybrid search (keyword + vector) or a reranker, since q4 was basically a ranking problem.

## One surprise

What surprised me was how the green tick (✓) in validate can fool you. All 5 questions showed ✓ for source-match, so at first glance everything looked perfect. But q4 had only 1/4 facts, and q1 and q2 also had 2/5 and 3/6. So retrieving the right story is not the same as retrieving the right paragraph, and the answer can still be half-baked. The source-match tick only tells you that the file was right, not that the answer was right. After this, I would always look at the facts score and the actual retrieved sections together, not just the tick.

## Validation output

Full output is in `mp2_validation.txt`. Quick summary of what I saw:

| Question | Source match | Facts matched |
|---|---|---|
| q1 red headed league (predefined) | ✓ | 2/5 |
| q2 speckled band (predefined) | ✓ | 3/6 |
| q3 blue carbuncle accomplice | ✓ | 3/3 |
| q4 scandal photograph hiding place | ✓ | 1/4 |
| q5 engineer's thumb cover story | ✓ | 4/4 |
