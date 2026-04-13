from flask import Flask, render_template, request
import pandas as pd
from bm25 import BM25Model

app = Flask(__name__)

# Load dataset
data = pd.read_csv('news_data.csv')
documents = data['article_text'].astype(str).tolist()

# Init BM25
bm25 = BM25Model(documents)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    query = request.form['query']
    limit = int(request.form.get('limit', 5))  

    raw_results = bm25.search(query)

    filtered_results = [r for r in raw_results if r['score'] > 0]

    results = []
    for result in filtered_results[:limit]:
        idx = result['index']
        row = data.iloc[idx]

        results.append({
            "rank": result["rank"],
            "score": result["score"],
            "title": row['title'],
            "author": row['author'],
            "url": row['url'],
            "main_image": row['main_image'],
            "tags": row['tag'],
            "text": row['article_text'],
        })

    return render_template("result.html", query=query, results=results)


if __name__ == '__main__':
    app.run(debug=True)
