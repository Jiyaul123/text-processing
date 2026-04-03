import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import stopwords
import re
import pandas as pd
import matplotlib.pyplot as plt
nltk.download('punkt_tab')
nltk.download('wordnet')

data = pd.read_csv("tripadvisor_hotel_reviews.csv")
print(data.head())


# // Convert reviews to lowercase
data["lower_reviews"] = data["Review"].str.lower()


# remove the stopwords

en_stopwords =  stopwords.words('english')
en_stopwords.remove("not")
data["review_no_stopwords"] = data["lower_reviews"].apply(lambda x: " ".join([word for word in x.split() if word not in (en_stopwords)]))

# * is replaced with star to avoid confusion with the tokenization process. 
# This is done before tokenization to ensure that the word "star" is treated as a single token rather than being split into multiple tokens due to the presence of the asterisk.
# and axis is set to 1 to apply the function row-wise across the DataFrame. This means that the lambda function will be applied to each row of the DataFrame, allowing us to process the "review_no_stopwords" column for each review individually.
data["review_no_stopwords_no_punctuation"] = data.apply(lambda x: re.sub(r'[*]', 'star', x["review_no_stopwords"]), axis=1)


data["review_no_stopwords_no_punctuation"] = data.apply(lambda x: re.sub(r'[^\w\s]', "", x["review_no_stopwords_no_punctuation"]), axis=1)

data["tokenized_reviews"] = data.apply(lambda x: word_tokenize(x["review_no_stopwords_no_punctuation"]), axis=1)

ps = PorterStemmer()
data["stemmed_reviews"] = data["tokenized_reviews"].apply(lambda tokens: [ps.stem(token) for token in tokens])

lemmexatizer = WordNetLemmatizer()
data["lemmatized_reviews"] = data["tokenized_reviews"].apply(lambda tokens: [lemmexatizer.lemmatize(token) for token in tokens])


token_clean = sum(data["lemmatized_reviews"], [])
unigram = pd.Series(nltk.ngrams(token_clean, 1)).value_counts().head(20).sort_values()
unigram.plot.barh(color="lightsalmon", figsize=(12, 8))
plt.title("Unigram Frequency")
plt.xlabel("Frequency")
plt.tight_layout()
plt.show()


bigram = (pd.Series(nltk.ngrams(token_clean, 2)).value_counts())
print(bigram)
