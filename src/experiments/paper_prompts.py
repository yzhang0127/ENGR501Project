# MemCoRe Appendix C prompts.

INGEST_SYSTEM = 'You are an expert Knowledge Graph Extractor. Output strictly valid JSON.'
GATE_SYSTEM = 'You are a Knowledge Graph Updater. Output strictly valid JSON.'


def ingestion_prompt(content):
    return f'''You are an expert Knowledge Graph Extractor. Your task is to analyze the [TARGET TURN] to extract structured metadata.
Input Text: {content}
Guidelines:
1. Keywords (Entities):
- Extract 3-5 specific Noun Phrases explicitly present in the text.
- Prioritize proper nouns (people, locations, organizations), concrete objects, and specific topics.
- Ignore conversational meta-roles, abstract terms, and speaker names acting purely as subjects.
- If the text is purely phatic, return an empty list.
2. Context (Factual Restatement):
- Rewrite the text into a self-contained factual statement.
- Only use information present in the Input Text.
- Resolve I/my/we using the speaker's name if it appears in the text; do not guess external pronoun antecedents.
- Start directly with the subject. Avoid 'The speaker says...'.
Output Format (JSON):
{{"keywords": ["entity1", "entity2"], "context": "Self-contained factual statement."}}'''


def gate_prompt(content, context, keywords, candidates):
    return f'''Role: You are a Knowledge Graph Updater. Evaluate the relationship between a NEW NODE and existing CANDIDATE NODES.
[NEW NODE]
Content: {content}
Context: {context}
Keywords: {keywords}
[CANDIDATE NODES]
{candidates}
Instructions:
1. Analyze each candidate. Determine relation_type: SUPPORTS, CONFLICTS, or RELATED_TO, and connection_strength in [0, 1].
2. Strength >= 0.7 (high redundancy): MERGE. Integrate details into the existing context without discarding any distinct information.
3. Strength >= 0.5 and < 0.7 (complementary): LINK. Keep separate contexts, establish an associative edge; related context may be enriched.
4. Strength < 0.5 (distinct): APPEND a new note.
5. CONFLICTS: LINK with contrast, irrespective of strength. Do not merge contradictory facts.
Return strictly valid JSON for EACH candidate, not just the best candidate:
{{"candidates": [{{"candidate_id": 1, "relation_type": "RELATED_TO", "connection_strength": 0.5}}]}}'''


def merge_prompt(original, incoming):
    return (f'Combine the existing and new factual contexts into one coherent, concise context. '
            f'Preserve every distinct fact, preserve temporal qualifications, and do not invent facts. '
            f'Return only merged text.\nExisting context: {original}\nNew context: {incoming}')


def link_context_prompt(original, incoming, relation):
    if relation == 'CONFLICTS':
        return (f'Preserve both potentially conflicting claims explicitly, with their temporal qualifiers, '
                f'without resolving the disagreement. Return only updated context.\n'
                f'Original context: {original}\nRelated new context: {incoming}')
    return (f'Enrich this existing note with a short reference to complementary information in the related '
            f'note. Preserve the original statement and do not conflate independent events. Return only updated '
            f'context.\nOriginal context: {original}\nRelated new context: {incoming}')


def query_prompt(query):
    return f'''Analyze the user query to identify its Target Taxonomy Category, extract key entities, and detect time-related intent.
Task 1: topic_desc (Target Category). Predict the Taxonomy Category or Subject Heading. Strict noun phrase, fewer than 8 words. Do NOT describe intent; name the topic.
Task 2: Keywords. Extract 3-5 core entities, technical terms, or specific concepts. Canonical singular form; exclude generic verbs and stop words.
Query: {query}
Output Format (JSON):
{{"topic_desc": "Concise Noun Phrase", "keywords": ["keyword1", "keyword2", "keyword3"]}}'''


def sufficiency_prompt(question, context, answer):
    return f'''You are a reflector agent that evaluates whether the current context and answer is sufficient to answer a question.
Question: {question}
Current Context and Current Answer:
{context}
Current Answer: {answer}
Evaluate whether the provided context and answer contains enough information to answer the question comprehensively.
If insufficient, identify what specific information is missing.
Output Format (JSON):
{{"sufficient": false, "missing_info": "description of missing information", "confidence": 0.0}}'''


def subquery_prompt(question, context, previous, missing):
    return f'''You are a Query Evolution Agent. Your goal is to decompose a complex user question into a specific, actionable sub-query to retrieve missing information from a Knowledge Graph.
Original Question: {question}
Current Known Information (Context): {context}
History of Reasoning Steps (Q&A): {previous}
MISSING INFORMATION: {missing}
Formulate the NEXT single sub-question targeting the missing information. Return None if enough information is available.
Sub-question:'''
