# ShopMate Customer Support Assistant: Evaluation Report

Generated on 2026-12-10 from 30 test questions.

## Results

| Metric | Score (0 to 1) | Rating | What it checks |
| --- | --- | --- | --- |
| Faithfulness | 0.90 | Good | Is every statement in the answer supported by the retrieved text? A low score means the model may be adding details that are not in the documents. |
| Answer relevancy | 0.87 | Good | Does the answer really address the question that was asked? A low score means the answer is off-topic, vague, or incomplete. |
| Context precision | 0.93 | Strong | Are the useful chunks ranked near the top of the search results? A low score means unhelpful chunks come before helpful ones. |
| Context recall | 0.87 | Good | Did the search find all the information needed for the correct answer? A low score means some needed facts were never retrieved. |

**Overall (simple average of the four metrics): 0.89**

Rating guide: Strong is 0.90 or more, Good is 0.80 to 0.89, Fair is 0.70 to 0.79, Needs work is below 0.70.

## Retrieval check

The expected document appeared in the top 4 results for 30 of 30 questions (hit rate 1.0). On average it appeared at position 1.27.

This check only tests whether the right document was found, not whether the exact sentence with the answer was found. Context recall (above) measures that.

## Evaluation setup

| Setting | Value |
| --- | --- |
| Chat model (Groq) | openai/gpt-oss-120b |
| RAGAS judge model (Groq) | openai/gpt-oss-120b |
| Embedding model (local, CPU) | sentence-transformers/all-MiniLM-L6-v2 |
| Chunk size | 500 |
| Chunk overlap | 80 |
| Chunks retrieved per question (top K) | 4 |
| Similarity threshold | 0.3 |

## What do these metrics mean?

Think of the assistant as a student taking an open-book exam. First it must find the right pages (retrieval), then it must write an answer using only those pages (generation). RAGAS uses a language model as a judge to score both parts.

- **Faithfulness:** Is every statement in the answer supported by the retrieved text? A low score means the model may be adding details that are not in the documents.
- **Answer relevancy:** Does the answer really address the question that was asked? A low score means the answer is off-topic, vague, or incomplete.
- **Context precision:** Are the useful chunks ranked near the top of the search results? A low score means unhelpful chunks come before helpful ones.
- **Context recall:** Did the search find all the information needed for the correct answer? A low score means some needed facts were never retrieved.

Context precision and context recall judge the finding part. Faithfulness and answer relevancy judge the answering part.

## Weakest questions

These five questions had the lowest average score. Reading them is the fastest way to see what to improve.

| Question | Faithfulness | Answer relevancy | Context precision | Context recall |
| --- | --- | --- | --- | --- |
| Can I return a damaged item? | 0.33 | 0.60 | 0.92 | 0.50 |
| Which products come with a 12-month warranty? | 1.00 | 0.52 | 1.00 | 0.00 |
| Does the warranty cover water damage? | 0.33 | 0.95 | 0.81 | 0.50 |
| Can I use more than one coupon on a single order? | 0.50 | 0.91 | 1.00 | 0.50 |
| Where is my refund sent if I paid with Cash on Delivery? | 0.00 | 0.98 | 1.00 | 1.00 |

## Where to improve next

The lowest average is **Context recall** (0.87). Ideas to try: Increase TOP_K, use larger chunks or more overlap, or add hybrid (keyword + vector) search.

These are ideas, not guaranteed fixes. Change one thing at a time and run the evaluation again to see if the score really improves.

<details>
<summary>All 30 questions</summary>

| Question | Expected source | Faithfulness | Answer relevancy | Context precision | Context recall |
| --- | --- | --- | --- | --- | --- |
| Can I return a damaged item? | return_and_refund_policy.pdf | 0.33 | 0.60 | 0.92 | 0.50 |
| How many days do I have to request a return? | return_and_refund_policy.pdf | 1.00 | 0.86 | 1.00 | 1.00 |
| How long does a refund take after my return is approved? | return_and_refund_policy.pdf | 1.00 | 0.95 | 1.00 | 1.00 |
| How long does standard delivery take? | shipping_and_delivery_policy.pdf | 1.00 | 1.00 | 1.00 | 1.00 |
| Is standard delivery free? | shipping_and_delivery_policy.pdf | 1.00 | 0.86 | 1.00 | 1.00 |
| How long is the warranty on electronics like earbuds and smartwatches? | warranty_policy.pdf | 1.00 | 0.96 | 1.00 | 1.00 |
| How long is the warranty on blenders and air fryers? | warranty_policy.pdf | 1.00 | 0.97 | 1.00 | 1.00 |
| Which payment methods does ShopMate accept? | payment_and_billing_faq.pdf | 1.00 | 0.93 | 1.00 | 1.00 |
| What should I do if money was deducted but my order was not placed? | payment_and_billing_faq.pdf | 0.75 | 0.90 | 1.00 | 1.00 |
| How long is a password reset link valid? | account_and_security_faq.pdf | 1.00 | 0.97 | 1.00 | 1.00 |
| What happens to my data when I delete my account? | account_and_security_faq.pdf | 1.00 | 0.77 | 1.00 | 1.00 |
| What is the price of the SoundPro Air Wireless Earbuds? | product_catalog.pdf | 1.00 | 0.97 | 1.00 | 1.00 |
| Which products come with a 12-month warranty? | product_catalog.pdf | 1.00 | 0.52 | 1.00 | 0.00 |
| Above what amount must a payment dispute be escalated? | support_escalation_guide.pdf | 1.00 | 0.83 | 1.00 | 1.00 |
| How quickly must agents acknowledge customer messages? | support_escalation_guide.pdf | 1.00 | 0.93 | 0.33 | 1.00 |
| Where is my refund sent if I paid with Cash on Delivery? | return_and_refund_policy.pdf | 0.00 | 0.98 | 1.00 | 1.00 |
| Can I return an opened beauty product? | return_and_refund_policy.pdf | 1.00 | 0.95 | 0.83 | 0.50 |
| How much does a change-of-mind return cost? | return_and_refund_policy.pdf | 1.00 | 0.81 | 1.00 | 1.00 |
| Is return shipping free for a damaged item? | return_and_refund_policy.pdf | 1.00 | 0.99 | 0.83 | 0.50 |
| Is same-day delivery available? | shipping_and_delivery_policy.pdf | 1.00 | 0.72 | 1.00 | 1.00 |
| Does ShopMate ship internationally? | shipping_and_delivery_policy.pdf | 1.00 | 1.00 | 1.00 | 0.67 |
| What happens if two delivery attempts fail? | shipping_and_delivery_policy.pdf | 1.00 | 0.81 | 1.00 | 1.00 |
| Does the warranty cover water damage? | warranty_policy.pdf | 0.33 | 0.95 | 0.81 | 0.50 |
| What do I need to submit a warranty claim? | warranty_policy.pdf | 1.00 | 0.58 | 1.00 | 1.00 |
| What should I do if I was charged twice for one order? | payment_and_billing_faq.pdf | 1.00 | 0.57 | 0.92 | 1.00 |
| Can I use more than one coupon on a single order? | payment_and_billing_faq.pdf | 0.50 | 0.91 | 1.00 | 0.50 |
| How long does ShopMate take to review a privacy request? | account_and_security_faq.pdf | 1.00 | 0.99 | 0.50 | 1.00 |
| What should I do if I get an unrecognized login alert? | account_and_security_faq.pdf | 1.00 | 0.99 | 0.83 | 1.00 |
| Does the HydroSteel water bottle have a warranty? | product_catalog.pdf | 1.00 | 0.99 | 1.00 | 1.00 |
| When are refunds approved automatically? | support_escalation_guide.pdf | 1.00 | 0.95 | 1.00 | 1.00 |

</details>

## Limitations

- RAGAS uses a language model as the judge, so scores can change a little from run to run. Differences of about 0.05 or less should not be treated as real.
- The same model wrote the answers and judged them. This can make the scores slightly too optimistic.
- The test set has only 30 questions, written from the same 7 synthetic documents, and every question has an answer in the documents.
- This evaluation does not test refusals (questions with no answer in the documents) or order-specific questions. Those were checked manually in the chat and API.
- Answer relevancy was measured with a single generated question per answer because the free Groq API accepts only one completion per request.
