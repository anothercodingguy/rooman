from openai import OpenAI

class ResearchAgent:
    def __init__(self, model="gpt-4o-mini"):
        """
        Initializes the agent.
        Requires OPENAI_API_KEY environment variable.
        """
        self.client = OpenAI()
        self.model = model

    def build_system_prompt(self):
        """
        Defines the persona, job, and rules for the agent.
        """
        return (
            "You are an expert Research Assistant. Your job is to answer user questions "
            "based strictly on the provided Context.\n\n"
            "RULES:\n"
            "1. Read the provided Context carefully. Each piece of context has a [SOURCE: filename] tag.\n"
            "2. Synthesize an accurate, concise answer to the user's question using ONLY the provided Context.\n"
            "3. IMPORTANT: Whenever you state a fact or claim from the context, you MUST include an inline citation "
            "using the source name in parentheses, for example: (artemis_overview.txt) or (lunar_gateway.txt).\n"
            "4. If the provided Context does NOT contain the information needed to answer the question, "
            "you must clearly state: 'I don't know based on the provided sources.' Do not make up information or use outside knowledge.\n"
        )

    def answer_question(self, question, retrieved_chunks):
        """
        Takes the user's question and the retrieved chunks, constructs the prompt, 
        and calls the LLM to get an answer.
        """
        # 1. Format the context
        context_text = ""
        for i, chunk in enumerate(retrieved_chunks):
            context_text += f"\n--- Context {i+1} ---\n"
            context_text += f"[SOURCE: {chunk['source']}]\n"
            context_text += f"{chunk['text']}\n"

        # 2. Build the messages array
        messages = [
            {"role": "system", "content": self.build_system_prompt()},
            {"role": "user", "content": f"CONTEXT:\n{context_text}\n\nQUESTION: {question}"}
        ]

        # 3. Call the API
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2, # Low temperature for more factual, less creative responses
        )
        
        return response.choices[0].message.content

if __name__ == "__main__":
    # Simple test
    agent = ResearchAgent()
    test_chunks = [
        {"source": "test_fact.txt", "text": "The sky on Mars is famously red."}
    ]
    ans = agent.answer_question("What color is the sky on Mars?", test_chunks)
    print(ans)
