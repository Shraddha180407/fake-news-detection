from rdflib import Graph

g = Graph()
g.parse("Ontology & Web Output/updated_fake_news.owl", format="xml")

query = """SELECT ?article ?score
WHERE {
  ?article rdf:type ex:FakeNews .
  ?article ex:hasVADERSentiment ?score .
}"""

results = g.query(query)

for row in results:
    print(row)
