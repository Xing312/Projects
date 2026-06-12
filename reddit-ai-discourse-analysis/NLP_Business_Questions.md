### NLP Business Questions and Insights

This document presents two concrete business questions addressed using the NLP pipeline outputs already generated and downloaded under `data/csv/nlp/`.

1) Which subreddits in our AI-related corpus exhibit the most positive vs. most negative average sentiment?
- Data: `data/csv/nlp/sentiment/comments/by_subreddit_date/csv/*.csv` (average daily sentiment by subreddit)
- Method: compute the mean of `avg_sentiment` per subreddit and rank to identify the 10 most positive and 10 most negative communities.
- Why it matters: highlights communities with systematically upbeat or critical sentiment, guiding community engagement and content strategy.

2) How does average sentiment evolve over time for the most active subreddits?
- Data: same as above, aggregated by month.
- Method: select the five subreddits with the most observations and compute monthly averages of `avg_sentiment`, then plot trends.
- Why it matters: reveals temporal patterns (e.g., spikes/dips around events), informing timing for announcements, campaigns, or moderation focus.

#### Visualization

The figure below contains:
- Left: Top/bottom 10 subreddits by average sentiment (bar chart).
- Right: Monthly sentiment trends for the five most active subreddits (line chart).

![NLP Sentiment Insights](./nlp_sentiment_insights.png)

Notes:
- Sentiment is a lightweight lexicon-based proxy and should be interpreted directionally. For deeper analysis, consider a domain-tuned transformer model.
- The lists of subreddits and time windows can be adjusted to align with specific business goals (e.g., only enterprise-relevant subreddits, particular quarters).


#### Results from the current run (based on the figure)

- Most positive average sentiment (examples from Top 10):
  - AIDiscussion (~0.10), AIEducation (~0.09)
  - robots, OpenSourceAI, aiamedev, AI_NewsAndTrends, AI_Agents, aipromptprogramming, ImageGenerators, ChatGPTPromptGenius (≈0.02–0.04)
- Most negative average sentiment (examples from Bottom 10; magnitudes are small and near zero):
  - LLM (≈−0.02), followed by AI_News, HumansAndAI, Prompt, Futurology, SelfDrivingCars, aiwars, technology, CharacterAI, reinforcementlearning (slightly negative, all close to 0)
- Monthly trends (Top 5 by volume in the right panel):
  - ChatGPTCoding shows the highest positive sentiment overall with noticeable month‑to‑month swings.
  - ChatGPT and ChatGPTPromptGenius are modestly positive with gentle variability; both recover after mid‑period dips.
  - CharacterAI remains relatively stable and low‑positive across months.
  - LangChain trends upward toward the end of the window, remaining mildly positive.

Caveats:
- Differences are small in absolute value (≈±0.02–0.10), so interpret relative rankings more than raw magnitudes.
- Lexicon sentiment can under/over-weight domain jargon; consider a supervised model for higher‑fidelity scoring.




# Question 3
Which AI discussion topics exhibit the highest sentiment polarization?
- Data:
  - `project/nlp/sentiment/comments/parquet/*.parquet` (per-comment sentiment)
  - `project/nlp/preprocessed/comments/*.parquet ` (tokenized text)
  - LDA topics learned using local sklearn LDA from ~24k sampled comments.
- Method: trained a 12-topic LDA model on 24k comments to assign each comment its dominant topic, then compute sentiment variance per topic and rank topics by variance to identify the most polarizing ones.
- Why It Matters: helps identify which AI-related discussions trigger conflict and heated debate, valuable for: moderation, product communication, and understanding community dynamics.

### Visualization

* X-axis = Topic ID from LDA
* Y-axis = variance of comment sentiment
* Higher bar = more polarized
* Lower bar = more uniform sentiment

![NLP Polarization](./polarization.png)

|   topic_id | top_terms                                                                                                                                  |
|-----------:|:-------------------------------------------------------------------------------------------------------------------------------------------|
|          0 | ['chatgpt', 'bot', 'https', 'com', 'image', 'discord', 'please', 'openai', 'conversation', 'prompt', 'post', 'ai']                         |
|          1 | ['reddit', 'mods', 'people', 'users', 'like', 'subs', 'party', 'apps', 're', 'sub', 'content', 'mod']                                      |
|          2 | ['apple', 'vr', 'years', 'like', 'get', 'still', 'people', 'car', 'much', 'make', 'buy', 'price']                                          |
|          3 | ['like', 'one', 'openai', 'media', 'social', 'microsoft', 'board', 'sounds', 'twitter', 'us', 'yes', 'company']                            |
|          4 | ['deleted', 'china', 'us', 'war', 'israel', 'hours', 'hamas', 'time', 'country', 'government', 'chinese', 'people']                        |
|          5 | ['ai', 'people', 'like', 'good', 'work', 'get', 'time', 'think', 'make', 'know', 'even', 'one']                                            |
|          6 | ['re', 'like', 'know', 'lol', 'think', 'right', 'data', 'want', 'yeah', 'one', 'say', 'way']                                               |
|          7 | ['use', 'ai', 'data', 'model', 'like', 'work', 'using', 'models', 're', 'also', 'one', 'code']                                             |
|          8 | ['app', 'like', 'reddit', 'time', 'use', 'people', 'back', 'get', 'll', 'well', 'one', 'site']                                             |
|          9 | ['comment', 'please', 'subreddit', 'post', 'comments', 'message', 'questions', 'moderators', 'thank', 'reddit', 'action', 'automatically'] |
|         10 | ['https', 'auto', 'format', 'redd', 'preview', 'width', 'webp', 'pjpg', 'jpeg', 'com', 'www', 'enabled']                                   |
|         11 | ['removed', 'voice', 'model', 'crazy', 'sky', 'lora', 'similar', 'img', 'hands', 'image', 'name', 'mode']                                  |


### Summary of Findings

- Topics mixing AI with geopolitics (Topic 4) create the highest polarization
- Discussions about companies (OpenAI, Microsoft) also generate strong emotional divergence
- Technical topics (formatting, model information) are low-variance and emotionally stable
- Redditors agree when talking about tech, but disagree strongly when AI intersects with politics, ethics, or company actions

# Question 4
How is comment length related to sentiment in AI discussions?
- Data: `project/nlp/sentiment/comments/parquet/`
(includes `sentiment` and `token_len`)
- Method: analyze sentiment distribution across comment length by binning comments into five length groups (1–10, 11–30, 31–60, 61–120, 120+ tokens) and generating box plots to compare sentiment medians, variance, and outliers per group.
- Why It Matters: Comment length often indicates the type of engagement:
  - Short comments: quick reactions, jokes, emotional bursts
  - Long comments: explanations, reasoning, detailed opinions

Understanding this helps interpret AI community behavior and highlights how emotional tone changes with depth of discussion.

### Visualization

* Each box = sentiment distribution for one length group
* Horizontal axis = comment length category (number of tokens)
* Vertical axis = sentiment (−1 to +1)
* More spread/outliers = more emotional variability

![Sentiment by Comment Length](./length_sentiment_boxplot.png)

### Findings

- Short comments (1–10 tokens) have: Widest sentiment spread with many extreme positive/negative outliers
  (Interpretation: “hot takes”, sarcasm, quick reactions)

- Medium-length (30–120 tokens): Narrower distribution, clustered near zero
   (neutral explanations or balanced opinions)

- Very long comments (120+): Slightly more positive median and low variance
(thoughtful, constructive discussion)

- Summary:
The shorter the comment, the more emotional it tends to be. Longer comments are consistently more neutral. Emotional volatility in AI-related communities primarily comes from quick, short remarks, not long-form explanations

# Question 5
What words appeared the most among all the AI related subreddits

# Question 6
What are top terms used in posts among the highest engaged AI-related subreddits

### Visualization

* Word cloud to show the frequency of words
![Word cloud](./nlp_submissions_wordcloud.png)

* Top terms in the AI-related subreddits
![word bar chart](./nlp_submissions_top_subreddits_terms.png)


### Findings

- The most prominent insight is the dominance of generative AI models, specifically ChatGPT, as the central topic of discussion in AI-related subreddits during 2023-2024. This is evident from the high-ranking terms like 'ai', 'chatgpt', 'model', and 'data' in the bar chart and their large size in the word cloud.

- The top terms used in the most popular AI posts suggests strong focus on the practical application and creation of content using these tools, indicated by the frequency of terms such as 'images', 'create', 'code', 'text', 'video', 'prompt', 'work', and 'help' in both plots, signaling user engagement in development, troubleshooting, and content generation.