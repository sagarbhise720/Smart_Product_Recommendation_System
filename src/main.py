import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Read the dataset
products = pd.read_csv("data/products.csv")

# Create Tags column
products["Tags"] = (
    products["Category"] + " " +
    products["Brand"] + " " +
    products["Description"]
)

# Convert text to vectors
tfidf = TfidfVectorizer()
vectors = tfidf.fit_transform(products["Tags"])

# Calculate similarity
similarity = cosine_similarity(vectors)

# Recommendation function
def recommend(product_name):
    # Find product index
    index = products[products["Product_Name"] == product_name].index[0]

    # Get similarity scores
    scores = list(enumerate(similarity[index]))

    # Sort by similarity (highest first)
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print(f"\nRecommendations for: {product_name}\n")

    # Skip the first result because it is the same product
    for i in scores[1:4]:
        print(products.iloc[i[0]]["Product_Name"])

# Test the recommendation system
recommend("iPhone 15")