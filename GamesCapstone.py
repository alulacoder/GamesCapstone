import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

data = pd.read_csv("games.csv")
data = data.drop_duplicates(subset="Title").reset_index(drop=True)

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(data["Genres"])

cos_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
indices = pd.Series(data.index, index=data["Title"])

def GetRecommendation(title, cos_sim=cos_sim):
    if title not in indices:
        return "Game not found in dataset"
    idx = indices[title]
    if isinstance(idx, pd.Series):
        idx = idx.iloc[0]
    sim_scores = list(enumerate(cos_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [i for i in sim_scores if i[0] != idx]
    sim_scores = sim_scores[0:10]
    games_indices = [i[0] for i in sim_scores]
    return data["Title"].iloc[games_indices]


choice = input("What game do you like? ")
if choice not in indices:
    print("The game is not in my dataset. Try another!")
else:
    print(f"\nIf you like {choice}, you might also like:")
    print(GetRecommendation(choice))
