# Databricks notebook source
# MAGIC %md 
# MAGIC # Gold Layer Implementation

# COMMAND ----------

# MAGIC %md ## Import Statements

# COMMAND ----------

from pyspark.sql.functions import (
    sum as _sum, avg as _avg, round as _round, count, col, current_timestamp,  lit
)

from delta.tables import DeltaTable

# COMMAND ----------

# MAGIC %sql
# MAGIC USE CATALOG ecommproj;
# MAGIC CREATE SCHEMA IF NOT EXISTS gold;

# COMMAND ----------

# MAGIC %md ## Common Variables

# COMMAND ----------

silver_table = "silver.orders_silver_unified"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.1 Daily Revenue by Vendor

# COMMAND ----------

# Create gold.daily_revenue_by_vendor aggregation.

# Columns:
# - date: Business date
# - source_vendor: VendorA, VendorB, VendorC
# - total_revenue_usd: SUM(total_amount_usd)
# - order_count: COUNT(order_id)
# - avg_order_value_usd: total_revenue / order_count
# - total_discount_usd: SUM(discount_amount_usd)
# - duplicate_count: currently assumed 0 (dedup happened in Silver)
# - _updated_at: current_timestamp()

daily_revenue_by_vendor_gold_table = "gold.daily_revenue_by_vendor"

# Read unified Silver Delta table
df_silver = spark.table(silver_table)

df_gold = (
    df_silver
    .groupBy(
        col("order_timestamp").cast("date").alias("date"),
        col("source_vendor")
    )
    .agg(
        _round(_sum("total_amount_usd"), 2).alias("total_revenue_usd"),
        count("order_id").alias("order_count"),
        _round(_sum("discount_amount_usd"), 2).alias("total_discount_usd")
    )
    .withColumn(
        "avg_order_value_usd",
        _round(col("total_revenue_usd") / col("order_count"), 2)
    )
    # Silver is already deduped, so duplicates at this level = 0
    .withColumn("duplicate_count", lit(0))
    .withColumn("_updated_at", current_timestamp())
    .orderBy("date", "source_vendor")
)

delta_table = DeltaTable.forName(spark, daily_revenue_by_vendor_gold_table)
if not spark.catalog.tableExists(daily_revenue_by_vendor_gold_table):
    (
        df_gold.write
        .format("delta")
        .mode("overwrite")
        .saveAsTable(daily_revenue_by_vendor_gold_table)
    )
else:
    (
        delta_table.alias("t")
        .merge(
            df_gold.alias("s"),
            "t.date = s.date AND t.source_vendor = s.source_vendor"
        )
        .whenMatchedUpdateAll()
        .whenNotMatchedInsertAll()
        .execute()
    )


# COMMAND ----------

# MAGIC %md
# MAGIC ##7.2 Daily Product Performance

# COMMAND ----------

# Create gold.daily_product_performance aggregation.

# Columns:
# - date: Business date
# - product_sku: Standardized SKU
# - units_sold: SUM(quantity)
# - revenue_usd: SUM(total_amount_usd)
# - order_count: COUNT(order_id)
# - avg_price_usd: AVG(unit_price_usd)
# - _updated_at: current_timestamp()

daily_product_performance_gold_table = "gold.daily_product_performance"

# Read unified Silver Delta table
df_silver = spark.table(silver_table)

df_gold = (
    df_silver
    .groupBy(
        col("order_timestamp").cast("date").alias("date"),
        col("product_sku")
    )
    .agg(
        _sum("quantity").alias("units_sold"),
        _round(_sum("total_amount_usd"), 2).alias("revenue_usd"),
        count("order_id").alias("order_count"),
        _round(_avg("unit_price_usd"), 2).alias("avg_price_usd")
    )
    .withColumn("_updated_at", current_timestamp())
    .orderBy("date", col("revenue_usd").desc())
)

delta_table = DeltaTable.forName(spark, daily_product_performance_gold_table)
if not spark.catalog.tableExists(daily_product_performance_gold_table):
    (
        df_gold.write
        .format("delta")
        .mode("overwrite")
        .saveAsTable(daily_product_performance_gold_table)
    )
else:
    (
        delta_table.alias("t")
        .merge(
            df_gold.alias("s"),
            "t.date = s.date AND t.product_sku = s.product_sku"
        )
        .whenMatchedUpdateAll()
        .whenNotMatchedInsertAll()
        .execute()
    )


# COMMAND ----------

# MAGIC %md
# MAGIC ##7.3 Daily Country Revenue

# COMMAND ----------

# Create gold.daily_country_revenue aggregation.

# Columns:
# - date: Business date
# - country_code: US, FR, DE, IT, ES, NL, JP, KR
# - total_revenue_usd: SUM(total_amount_usd)
# - order_count: COUNT(order_id)
# - _updated_at: current_timestamp()


daily_country_revenue_gold_table = "gold.daily_country_revenue"

# Read unified Silver Delta table
df_silver = spark.table(silver_table)

df_gold = (
    df_silver
    .groupBy(
        col("order_timestamp").cast("date").alias("date"),
        col("country_code")
    )
    .agg(
        _round(_sum("total_amount_usd"), 2).alias("total_revenue_usd"),
        count("order_id").alias("order_count")
    )
    .withColumn("_updated_at", current_timestamp())
    .orderBy("date", col("total_revenue_usd").desc())
)

# Write as managed Delta table (Gold)
delta_table = DeltaTable.forName(spark, daily_country_revenue_gold_table)
if not spark.catalog.tableExists(daily_country_revenue_gold_table):
    (
        df_gold.write
        .format("delta")
        .mode("overwrite")
        .saveAsTable(daily_country_revenue_gold_table)
    )
else:
    (
        delta_table.alias("t")
        .merge(
            df_gold.alias("s"),
            "t.date = s.date AND t.country_code = s.country_code"
        )
        .whenMatchedUpdateAll()
        .whenNotMatchedInsertAll()
        .execute()
    )


# COMMAND ----------

# MAGIC %md
# MAGIC ##7.4 Promotional Campaign Analysis (Day 30+)

# COMMAND ----------

"""
Analyze promotional campaign effectiveness (Vendor A v2 only).

Columns:
- promo_code
- usage_count
- total_discount_given_usd
- total_revenue_with_promo_usd
- avg_order_value_usd
- total_loyalty_points_awarded
- _updated_at
"""


promo_analysis_gold_table = "gold.promo_analysis"

# Read unified Silver Delta table
df_silver = spark.table(silver_table)

# Filter to records with promo codes (effectively Vendor A v2)
df_promo = df_silver.filter(col("promo_code").isNotNull())

df_gold = (
    df_promo
    .groupBy("promo_code")
    .agg(
        count("order_id").alias("usage_count"),
        _round(_sum("discount_amount_usd"), 2).alias("total_discount_given_usd"),
        _round(_sum("total_amount_usd"), 2).alias("total_revenue_with_promo_usd"),
        _round(_avg("total_amount_usd"), 2).alias("avg_order_value_usd"),
        _sum("loyalty_points").alias("total_loyalty_points_awarded")
    )
    .withColumn("_updated_at", current_timestamp())
    .orderBy(col("usage_count").desc())
)

# Write as managed Delta table (Gold)
delta_table = DeltaTable.forName(spark, promo_analysis_gold_table)
if not spark.catalog.tableExists(promo_analysis_gold_table):
    (
        df_gold.write
        .format("delta")
        .mode("overwrite")
        .saveAsTable(promo_analysis_gold_table)
    )
else:
    (
        delta_table.alias("t")
        .merge(
            df_gold.alias("s"),
            "t.promo_code = s.promo_code"
        )
        .whenMatchedUpdateAll()
        .whenNotMatchedInsertAll()
        .execute()
    )
