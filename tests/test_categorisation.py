from langchain_ollama import ChatOllama



# dummy data items
dates = [
"01-May-2026",
"01-May-2026",
"02-May-2026",
"02-May-2026",
"03-May-2026",
"03-May-2026",
"04-May-2026",
"04-May-2026",
"05-May-2026",
"05-May-2026"
]

descriptions = [
"Tesco Superstore",
"Salary Payment – ACME Ltd",
"Transport for London (TfL)",
"Pret A Manger",
"Netflix Subscription",
"Shell Petrol Station",
"Amazon Marketplace",
"Direct Debit – British Gas",
"Gym Membership",
"PayPal Transfer (Freelance Work)"
]

amounts = [
-54.32,
+2850.00,
-3.20,
-6.50,
-10.99,
-48.75,
-23.99,
-72.10,
-35.00,
+150.00
]

categories = [
"Groceries",
"Income",
"Transport",
"Dining / Takeaway",
"Entertainment",
"Fuel / Transport",
"Shopping",
"Utilities",
"Health & Fitness",
"Side Income"
]

def categorize_spending(description, category):
    return f"""You are a skillful researcher who knows how to categorize bankstatement items into particular spending categories.
            The spending categories that you will use belong to the group nested under the <spending></spending> tags.
            <spending>
            {category}
            </spending>

            <instruction>
            Categorize into one of the spending categories the description provided.
            Only respond with the category name without explaining. Use the example to help you.
            </instruction>

            <Example>
            Description: Argos super store
            Category: Entertainment
            </Example>
            
            Description: {description}
            Category:
            """

models = ["qwen3.5:4b", "codegemma:7b", "codegemma:2b", "granite4:tiny-h"] 


def test_categorise_bankstatement_desc(llm):
    llm = ChatOllama(
        model=llm,
        temperature=0,
        reasoning=False,
        num_ctx=256,
        num_gpu=1,
        top_k=25,
        top_p=0.1

    )
    for i, desc in enumerate(descriptions):
        sys_prompt = categorize_spending(desc, categories[i])
        messages = [
            (
                "system", 
                sys_prompt
            ),
            ("human", "Categorize this spending item."),
        ]
        ai_msg = llm.invoke(messages)
        print("|AI response:", ai_msg.content, "| Description:", desc, "| Category:", categories[i])


if __name__ == "__main__":
    test_categorise_bankstatement_desc(llm=models[3])