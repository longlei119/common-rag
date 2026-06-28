import pymysql
import json
conn = pymysql.connect(host='127.0.0.1', port=3306, user='root', password='root', database='standard_rag', charset='utf8mb4', cursorclass=pymysql.cursors.DictCursor)
cursor = conn.cursor()

cursor.execute('SELECT chunk_id, content, tokens FROM chunks WHERE doc_id="cde8e2a54b23d7344bc551681b13c01f"')
chunks = cursor.fetchall()

with open('chunk_check.json', 'w', encoding='utf-8') as f:
    result = []
    for c in chunks:
        result.append({
            'chunk_id': c['chunk_id'],
            'content_len': len(c['content']),
            'tokens': c['tokens'],
            'content': c['content']
        })
    json.dump(result, f, ensure_ascii=False, indent=2)
    print('Saved to chunk_check.json, chunks:', len(chunks))

conn.close()