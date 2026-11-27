def test_checkout_price_idempotency_and_analytics(client):
    path='/api/v1/store/maya/checkout'
    assert client.post(path,json={'course_id':'ml-foundations'}).status_code==409
    r=client.post(path,json={'course_id':'sql-basics','source':'catalog','amount_cents':1})
    assert r.status_code==200 and r.json()['amount_cents']==4900
    assert client.post(path,json={'course_id':'sql-basics'}).json()['already_owned']
    stats=client.get('/api/v1/store/owner/analytics').json()
    assert stats['sales_count']==1 and stats['revenue_cents']==4900
    assert sum(x['revenue_cents'] for x in stats['monthly'])==4900
    assert client.get('/api/v1/store/jordan/purchases').json()==[]

def test_delivered_attribution_and_completion(client):
    base='/api/v1/store/maya'
    assert client.post(base+'/checkout',json={'course_id':'sql-basics','source':'recommendation'}).status_code==409
    assert client.post(base+'/complete',json={'course_id':'sql-basics'}).status_code==409
    rec=client.post(base+'/recommendations').json()['recommendations']
    cid=rec[0]['course_id']
    client.post(base+'/recommendations')
    assert client.get('/api/v1/store/owner/analytics').json()['delivered_pairs']==len(rec)
    assert client.post(base+'/checkout',json={'course_id':cid,'source':'recommendation'}).status_code==200
    assert client.post(base+'/complete',json={'course_id':cid}).status_code==200
    s=client.get('/api/v1/store/owner/analytics').json()
    assert s['attributed_purchases']==1 and s['completion_rate']==1
    assert cid not in [x['course_id'] for x in client.post(base+'/recommendations').json()['recommendations']]

def test_catalog_and_history(client):
    c=client.get('/api/v1/store/maya/catalog').json()
    assert len(c)==19 and next(x for x in c if x['id']=='python-basics')['owned']
    assert next(x for x in c if x['id']=='ml-foundations')['missing']
    assert client.post('/api/v1/store/unknown/checkout',json={'course_id':'sql-basics'}).status_code==404
    assert client.post('/api/v1/store/maya/checkout',json={'course_id':'python-basics'}).status_code==409
    assert client.get('/api/v1/store/owner/analytics').json()['completion_rate'] is None

def test_assessment_changes_business_gap_counts(client):
    base='/api/v1/store/owner/analytics'
    before=client.get(base).json()
    assert before['skill_gaps']['statistics']==1
    assert before['career_goals']['AI Engineer']==1
    assert client.post('/api/v1/learners/maya/assessments',json={'skill':'statistics','score':75}).status_code==200
    assert client.get(base).json()['skill_gaps'].get('statistics',0)==0
