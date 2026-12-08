# CELL 27 — Interactive Streamlit playground
import streamlit as st
import pandas as pd
import numpy as np
import re, html, io, zipfile
import nltk
import requests
from pathlib import Path
from collections import Counter
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.util import ngrams
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from wordcloud import WordCloud
st.set_page_config(page_title="NLP Playground",page_icon="🧪",layout="wide")
st.markdown("""<style>
.block-container{max-width:1250px;padding-top:2rem} .hero{background:#123b43;color:white;padding:28px;border-radius:16px;margin-bottom:20px} .hero h1{color:white;margin:0} .hero p{color:#cce9e5} .chip{display:inline-block;background:#e0f2ef;color:#135c55;padding:7px 11px;border-radius:8px;margin:3px;font-family:monospace} .step{border:1px solid #a4c9c4;border-radius:12px;padding:15px;text-align:center;font-weight:600} div[data-testid="stMetric"]{border:1px solid #a4c9c4;padding:14px;border-radius:12px}
</style><div class="hero"><small>INTERACTIVE LAB / CHAPTER 7</small><h1>NLP Playground</h1><p>From real customer feedback to language patterns, numerical features and sentiment predictions.</p></div>""",unsafe_allow_html=True)
@st.cache_resource
def setup_nltk():
    for resource in ('stopwords', 'wordnet', 'omw-1.4'):
        if not nltk.download(resource, quiet=True):
            raise RuntimeError(f'Could not download NLTK resource: {resource}')

@st.cache_data
def load():
    local = Path(__file__).parent / 'reviews.csv'
    if local.exists():
        return pd.read_csv(local).dropna(subset=['review', 'sentiment'])
    # Same UCI source and sampling procedure as the notebook.
    url = 'https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip'
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        name = next(f for f in z.namelist() if f.endswith('amazon_cells_labelled.txt'))
        raw = pd.read_csv(z.open(name), sep='\t', header=None, names=['review','label'], quoting=3)
    raw = raw.dropna().drop_duplicates('review')
    raw['sentiment'] = raw['label'].map({0:'Negative',1:'Positive'})
    return pd.concat([raw[raw.sentiment == label].sample(100, random_state=42) for label in ['Positive','Negative']])[['review','sentiment']].sample(frac=1, random_state=42).reset_index(drop=True)

try:
    setup_nltk()
    df = load()
except Exception as exc:
    st.error(f'Could not initialize the playground: {exc}')
    st.info('Check internet access or upload reviews.csv alongside app.py.')
    st.stop()
stop=set(stopwords.words('english'))-{'not','no','nor'}
lm=WordNetLemmatizer()
def process(text,lower=True,remove=True,lemma=True,regex=True):
    if lower: text=text.lower()
    text=re.sub(r"n['’]t\b",' not',text,flags=re.I)
    words=re.findall(r'[A-Za-z]+',text) if regex else text.split()
    return [lm.lemmatize(w) if lemma else w for w in words if not remove or w.lower() not in stop]
def chips(words):
    st.markdown(''.join('<span class="chip">'+html.escape(str(w))+'</span>' for w in words) or 'No tokens',unsafe_allow_html=True)
st.sidebar.header('Experiment controls')
text=st.sidebar.text_area('Your review','The battery life is excellent but the camera is poor.')
lower=st.sidebar.checkbox('Lowercase',True)
regex=st.sidebar.checkbox('Regex cleaning',True)
remove=st.sidebar.checkbox('Remove stop words',True)
lemma=st.sidebar.checkbox('Lemmatization',True)
rep=st.sidebar.radio('Representation',['TF-IDF','Bag of Words'])
order=st.sidebar.selectbox('Feature n-grams',['Unigrams','Unigrams + bigrams'])
alpha=st.sidebar.slider('Naive Bayes smoothing α',0.1,5.0,1.0,0.1)
max_features=st.sidebar.slider('Vocabulary limit',50,1000,500,50)
test_size=st.sidebar.slider('Test fraction',0.2,0.4,0.2,0.05)
opts=(lower,remove,lemma,regex)
clean=' '.join(process(text,*opts))
@st.cache_resource
def train(reviews,labels,opts,rep,order,alpha,max_features,test_size):
    docs=[' '.join(process(t,*opts)) for t in reviews]
    a,b,y,z=train_test_split(docs,labels,test_size=test_size,random_state=42,stratify=labels)
    cls=TfidfVectorizer if rep=='TF-IDF' else CountVectorizer
    vec=cls(max_features=max_features,ngram_range=(1,2) if order=='Unigrams + bigrams' else (1,1),lowercase=False)
    m=MultinomialNB(alpha=alpha).fit(vec.fit_transform(a),y)
    p=m.predict(vec.transform(b))
    return vec,m,z,p
vec,model,y,pred=train(tuple(df.review),tuple(df.sentiment),opts,rep,order,alpha,max_features,test_size)
v=vec.transform([clean])
cols=st.columns(4)
for c,label,val in zip(cols,['Sample reviews','Vocabulary','Test accuracy','Test reviews'],[len(df),len(vec.vocabulary_),f'{accuracy_score(y,pred):.1%}',len(y)]): c.metric(label,val)
st.caption('Source: UCI Amazon labelled review sentences. Balanced sample, not overall Amazon satisfaction. Settings retrain on a fixed seeded split; repeated tuning can bias test accuracy.')
cols=st.columns(5)
for c,s in zip(cols,['01 · Mine','02 · Clean','03 · Model language','04 · Represent','05 · Classify']): c.markdown(f'<div class="step">{s}</div>',unsafe_allow_html=True)
tabs=st.tabs(['Review explorer','Preprocessing lab','Language model','Representation lab','Classification lab'])
with tabs[0]:
    st.subheader('Discover customer experiences')
    label=st.selectbox('Filter sentiment',['All','Positive','Negative'])
    query=st.text_input('Search review text')
    subset=df if label=='All' else df[df.sentiment==label]
    subset=subset[subset.review.str.contains(query,case=False,regex=False)]
    st.dataframe(subset[['review','sentiment']],use_container_width=True)
    for c,l in zip(st.columns(2),['Positive','Negative']):
        with c:
            st.markdown('**'+l+' — frequent terms**')
            words=' '.join(' '.join(process(t,*opts)) for t in df[df.sentiment==l].review)
            if words.strip():
                st.image(WordCloud(width=700,height=300,background_color='white',colormap='viridis' if l=='Positive' else 'Oranges').generate(words).to_array())
                st.bar_chart(pd.Series(dict(Counter(words.split()).most_common(8))))
    st.info('Compare the two groups to discover recurring strengths and complaints. Frequency alone does not establish a product defect.')
with tabs[1]:
    st.subheader('Watch text transform')
    st.write('Original text:',text)
    st.markdown('**Tokenization**'); chips(process(text,lower,False,False,regex))
    st.markdown('**After selected preprocessing**'); chips(clean.split())
    st.code(clean or '(empty)')
    st.caption('Toggle the controls to see which words disappear or change. Negation words are preserved.')
with tabs[2]:
    st.subheader('Predict the next word')
    n=st.radio('Language model order',[1,2,3],horizontal=True)
    counts=Counter(g for r in df.review for g in ngrams(re.findall(r'[a-z]+',r.lower()),n))
    context=st.text_input('Context (last n−1 words)','good' if n==2 else 'very good' if n==3 else '',key=f'context{n}')
    prefix=tuple(re.findall(r'[a-z]+',context.lower())[-(n-1):]) if n>1 else ()
    candidates=Counter({g[-1]:c for g,c in counts.items() if g[:-1]==prefix})
    total=sum(candidates.values())
    st.latex(r'P(w|context)=C(context,w)/C(context)')
    if total:
        table=pd.DataFrame([(w,c,c/total) for w,c in candidates.most_common(10)],columns=['Next word','Count','Probability'])
        st.bar_chart(table.set_index('Next word')['Probability']); st.dataframe(table)
    else: st.warning('No observed continuation. Try another context or a smaller n-gram order.')
    st.markdown('**N-grams in your input**'); chips([' '.join(g) for g in ngrams(re.findall(r'[a-z]+',text.lower()),n)])
with tabs[3]:
    st.subheader('Turn words into numbers')
    names=vec.get_feature_names_out(); values=v.toarray()[0]
    features=pd.DataFrame({'Feature':names,'Weight':values}).query('Weight > 0').sort_values('Weight',ascending=False)
    if len(features): st.bar_chart(features.head(15).set_index('Feature')); st.dataframe(features)
    else: st.warning('No input features are in the training vocabulary.')
    st.caption('BoW counts occurrences; TF-IDF uses corpus-based smoothed IDF and L2 normalization.')
    mode=st.radio('Matrix orientation',['DTM','TDM'],horizontal=True)
    preview=pd.DataFrame(vec.transform([' '.join(process(t,*opts)) for t in df.review.head(8)]).toarray(),columns=names)
    preview=preview.loc[:,(preview!=0).any()].iloc[:,:20]
    st.dataframe(preview if mode=='DTM' else preview.T)
    st.markdown('**Integer encoding (local vocabulary demonstration)**')
    ids={w:i+1 for i,w in enumerate(dict.fromkeys(clean.split()))}; st.write(ids); st.write([ids[w] for w in clean.split()])
with tabs[4]:
    st.subheader('Experiment with Naive Bayes')
    st.caption('Change α, vocabulary, representation or split in the sidebar to retrain. This is a statistical classifier, not a neural network.')
    if v.nnz:
        probs=model.predict_proba(v)[0]; result=model.predict(v)[0]
        st.markdown('### Predicted sentiment: '+result)
        for label,prob in zip(model.classes_,probs):
            st.write(f'{label}: {prob:.1%}'); st.progress(float(prob))
        st.caption('Model probabilities are not calibrated guarantees.')
        delta=model.feature_log_prob_[list(model.classes_).index('Positive')]-model.feature_log_prob_[list(model.classes_).index('Negative')]
        evidence=pd.DataFrame({'Feature':names,'Positive log-evidence':values*delta}).loc[values>0]
        st.bar_chart(evidence.set_index('Feature')); st.caption('Positive bars favor positive sentiment; negative bars favor negative sentiment.')
    else: st.warning('Enter a review containing known features to predict.')
    st.markdown('**Held-out evaluation**')
    st.dataframe(pd.DataFrame(confusion_matrix(y,pred,labels=['Negative','Positive']),index=['Actual negative','Actual positive'],columns=['Predicted negative','Predicted positive']))
    st.dataframe(pd.DataFrame(classification_report(y,pred,output_dict=True,zero_division=0)).T)
