from spider_files.spider_pipeline import SpiderPipeline


pipeline = SpiderPipeline(
    dataset_path="/home/eduardo-monteiro/faculdade/IC/Text-to-SQL-Projeto-de-IC-/data/datasets/spider/evaluation_examples/examples/train_spider.json",
    tables_path="/home/eduardo-monteiro/faculdade/IC/Text-to-SQL-Projeto-de-IC-/data/datasets/spider/evaluation_examples/examples/tables.json",
    model_name="microsoft/phi-2"
)

result = pipeline.evaluate_sample(0)

print("\nDatabase:")
print(result["db_id"])

print("\nQuestion:")
print(result["question"])

print("\nExpected:")
print(result["gold_sql"])

print("\nGenerated:")
print(result["predicted_sql"])