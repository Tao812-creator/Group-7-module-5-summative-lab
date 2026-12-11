Summative Lab – Analytics Firm Clients: Customer Reviews Analysis
Project Overview
This project analyses customer reviews using three data science approaches:
1. Natural Language Processing (NLP) – cleans review text and identifies common words and phrases.
2. Time Series Analysis – explores how review volume and average customer ratings change over time.
3. Neural Networks – uses review text to predict customer star ratings.
The analysis is based on the amazon_reviews_lab.csv dataset, containing 997 customer reviews.
Objectives
- Explore the structure and rating distribution of customer reviews.
- Clean and preprocess review text for analysis.
- Identify frequent words and two-word phrases (bigrams).
- Visualise customer review activity and rating trends over time.
- Train and evaluate a neural network that predicts ratings from review text.
- Identify limitations and possible improvements to the analysis.
Dataset
The notebook expects a CSV file named:
amazon_reviews_lab.csv
The analysis uses these columns:
- review_text – the written customer review.
- rating – the customer star rating (1–5).
- timestamp – the date/time associated with the review.
Make sure the CSV file is in the same working directory as the notebook before running it.
Tools and Libraries
The notebook uses Python and the following libraries:
- pandas and numpy – data handling and numerical operations.
- matplotlib and seaborn – charts and visualisations.
- nltk – tokenisation, stopword removal and lemmatisation.
- collections.Counter – word and bigram frequency counts.
- scikit-learn – TF-IDF vectorisation, data splitting, class weighting and model evaluation.
- tensorflow / keras – neural network construction and training.
NLTK data resources used include punkt, stopwords, wordnet and the relevant tokenizer resources downloaded in the notebook.
Project Structure
.
├── C09_M08(1).ipynb
├── amazon_reviews_lab.csv
└── README.md
Analysis and Methodology
Part 1: Natural Language Processing (NLP)
The review text is prepared for analysis by:
1. Converting text to lowercase.
2. Removing URLs and punctuation.
3. Tokenising the text.
4. Keeping alphabetic tokens.
5. Removing English stopwords.
6. Lemmatizing the remaining words.
The cleaned tokens are used to calculate word frequencies and bigrams. Bar charts display the 15 most common words and bigrams.

Key findings recorded in the notebook:
- Customer feedback is generally positive; approximately 77% of reviews have ratings of 4 or 5 stars.
- Common terms include words such as “great”, “good”, “well” and “work”.
- Frequently occurring phrases include “battery life”, “touch screen”, “sd card”, “work great” and “work well”.
- The phrases indicate that customers discuss product features, product models, ease of use and customer service.
Part 2: Time Series Analysis
The timestamp column is converted to a datetime format and used as the time index. Reviews are grouped by month to calculate:
- Monthly review volume.
- Monthly average star rating.
- A three-month rolling average of monthly ratings, focusing on 2010 onwards.
Months with no reviews are treated as having no average rating (NaN), rather than assigning them a zero rating.

Key findings recorded in the notebook:
- The dataset covers approximately 2000 to July 2014.
- Review activity is very sparse before 2010; 103 of the 171 calendar months have no reviews.
- Review volume increased from 131 reviews in 2010 to 325 in 2013.
- The 2014 data is partial, ending in July.
- Average yearly ratings from 2010 to 2014 are approximately 3.9–4.3 out of 5.
- Ratings show a modest upward trend, while the rolling average helps reduce month-to-month fluctuations.
Because the early years contain very few reviews, the notebook focuses its rolling-average analysis on 2010–2014.
Part 3: Neural Network Rating Prediction
A neural network is trained to predict a review's star rating from its text.

The modelling workflow includes:
1. Filling missing review text with empty strings.
