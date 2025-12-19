import easyocr
reader = easyocr.Reader(['en', 'ch_sim'])
result = reader.readtext('823691251133809-1.jpg')
texts = [r[1] for r in result]
print(" ".join(texts))
