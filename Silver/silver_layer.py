# Databricks notebook source
# MAGIC %md 
# MAGIC # Silver Layer Implementation

# COMMAND ----------

# MAGIC %md ## Import Statements

# COMMAND ----------

from pyspark.sql.functions import coalesce, to_timestamp, col, when, lit, regexp_replace

# COMMAND ----------

# MAGIC %sql
# MAGIC USE CATALOG ecommproj;
# MAGIC CREATE SCHEMA IF NOT EXISTS silver;

# COMMAND ----------

# MAGIC %md 
# MAGIC ## Vendor A Data Processing 

# COMMAND ----------

# MAGIC %md
# MAGIC **1) Ensures required columns exist<br/>**
# MAGIC     If email, customer_email, promo_code, loyalty_points, discount_pct, unit_price, total_amount are missing, it creates them as NULL with proper types.
# MAGIC
# MAGIC **2) Unifies email column<br/>**
# MAGIC     customer_email = coalesce(email, customer_email)<br/>
# MAGIC     So both schema v1 & v2 map to one column.
# MAGIC
# MAGIC **3) Converts order date<br/>**
# MAGIC     order_timestamp = to_timestamp(order_date, "MM/dd/yyyy")
# MAGIC     
# MAGIC **4) Standardizes money columns (USD)<br/>**
# MAGIC     unit_price_usd and total_amount_usd as decimal(10,2).
# MAGIC
# MAGIC **5) Computes discount<br/>**
# MAGIC     discount_amount_usd = unit_price * quantity * discount_pct / 100 (for v2 rows where discount_pct is present).
# MAGIC
# MAGIC **6) Normalizes payment method<br/>**
# MAGIC     apple_pay / google_pay → mobile_wallet.
# MAGIC
# MAGIC **7) Adds metadata columns<br/>**
# MAGIC     country_code = 'US', source_currency = 'USD', exchange_rate = 1, vat_amount_usd = NULL.
# MAGIC
# MAGIC **8) Returns a clean, canonical Silver schema<br/>**
# MAGIC     With columns like order_id, order_timestamp, customer_email, product_sku, quantity, total_amount_usd, discount_amount_usd, payment_method, country_code, promo_code, loyalty_points, source_vendor, etc

# COMMAND ----------

# DBTITLE 1,normalize_vendor_a function
def normalize_vendor_a(df):
    # Ensure optional columns exist
    for col_name, dtype in [
        ("email",           "string"),
        ("customer_email",  "string"),
        ("promo_code",      "string"),
        ("loyalty_points",  "decimal(10,2)"),
        ("discount_pct",    "decimal(10,2)"),
        ("unit_price",      "decimal(10,2)"),
        ("total_amount",    "decimal(10,2)")
    ]:
        if col_name not in df.columns:
            df = df.withColumn(col_name, lit(None).cast(dtype))

    # Handle column rename: v1 has customer_email, v2 has email
    df = df.withColumn(
        "customer_email",
        coalesce(col("email"), col("customer_email"))
    )
    # display(df.where(col("email").isNotNull()))

    df = df.withColumn(
        "order_timestamp",
        to_timestamp(col("order_date"), "MM/dd/yyyy")
    )

    # Add line number as default 1
    df = df.withColumn("line_number", lit(1))


    # Currency already USD - direct conversion
    df = df.withColumn("unit_price_usd",  col("unit_price").cast("decimal(10,2)"))
    df = df.withColumn("total_amount_usd", col("total_amount").cast("decimal(10,2)"))

    # Discount amount (for v2)
    df = df.withColumn(
    "discount_amount_usd",
    (
        when(
            col("discount_pct").isNotNull(),
            col("unit_price").cast("decimal(10,2)")
            * col("quantity").cast("decimal(10,2)")
            * col("discount_pct") / 100
        )
        .otherwise(lit(None))
    ).cast("decimal(10,2)")
    )

    # Payment method standardization
    df = df.withColumn(
        "payment_method",
        when(col("payment_method") == "apple_pay",  lit("mobile_wallet"))
            .when(col("payment_method") == "google_pay", lit("mobile_wallet"))
            .otherwise(col("payment_method"))
    )

    # Country + currency metadata
    df = df.withColumn("country_code",     lit("US"))
    df = df.withColumn("source_currency",  lit("USD"))
    df = df.withColumn("exchange_rate",    lit(1.0).cast("decimal(10,6)"))
    df = df.withColumn("vat_amount_usd",   lit(None).cast("decimal(10,2)"))

    return df.select(
            col("order_id"),
            col("line_number"),
            col("order_timestamp"),
            col("customer_email"),
            col("product_sku"),
            col("quantity").cast("double"),
            col("unit_price_usd"),
            col("total_amount_usd"),
            col("discount_amount_usd"),
            col("payment_method"),
            col("country_code"),
            col("promo_code"),
            col("loyalty_points").cast("double"),
            col("source").alias("source_vendor"),
            col("source_currency"),
            col("exchange_rate"),
            col("vat_amount_usd"),
            col("ingestionTime"),
            col("source"),
        )

# COMMAND ----------

    df = df.withColumn("country_code",     lit("US"))
    df = df.withColumn("source_currency",  lit("USD"))
    df = df.withColumn("exchange_rate",    lit(1.0).cast("decimal(10,6)"))
    df = df.withColumn("vat_amount_usd",   lit(None).cast("decimal(10,2)"))


# COMMAND ----------

# MAGIC %md
# MAGIC ## Vendor B Data Processing 

# COMMAND ----------

# MAGIC %md
# MAGIC **1) Makes sure required columns exist**<br/>
# MAGIC     If any of these are missing: order_date, unit_price, total_amount, vat_amount, product_code, customer_email, quantity, country_code, payment_method → it creates them as NULL with the right type. This avoids errors later.
# MAGIC
# MAGIC **2) Parses the order date**<br/>
# MAGIC     order_timestamp = to_timestamp(order_date, "dd-MM-yyyy")
# MAGIC
# MAGIC **3) Cleans and parses EUR money strings**<br/>
# MAGIC     Input like: €24,99
# MAGIC     Removes €, replaces , with ., casts to decimal(10,2)
# MAGIC     → unit_price_eur, total_amount_eur, vat_amount_eur
# MAGIC
# MAGIC **4) Converts EUR → USD**<br/>
# MAGIC     Using EUR_TO_USD = 0.92:<br/>
# MAGIC     unit_price_usd = unit_price_eur / 0.92<br/>
# MAGIC     total_amount_usd = total_amount_eur / 0.92<br/>
# MAGIC     vat_amount_usd = vat_amount_eur / 0.92<br/>
# MAGIC
# MAGIC **5) Normalizes SKUs**<br/>
# MAGIC     Maps short codes to canonical SKUs:<br/>
# MAGIC     WID500 → WIDGET-500<br/>
# MAGIC     GADX1 → GADGET-X1<br/>
# MAGIC     etc.
# MAGIC     Result column: product_sku.
# MAGIC
# MAGIC     Standardizes payment method
# MAGIC
# MAGIC **6) carte_bancaire → bank_card**<br/>
# MAGIC     Others kept as-is.<br/>
# MAGIC     Fills promotion-related fields<br/>
# MAGIC
# MAGIC **7) Vendor B has no promos, so:**
# MAGIC     discount_amount_usd, promo_code, loyalty_points are set to NULL.
# MAGIC
# MAGIC **8) Adds currency metadata**
# MAGIC     source_currency = 'EUR'<br/>
# MAGIC     exchange_rate = 0.92<br/>
# MAGIC
# MAGIC **9) Returns canonical Silver columns**<br/>
# MAGIC     A clean projection with:<br/>
# MAGIC     order_id, order_timestamp, customer_email, product_sku, quantity, unit_price_usd, total_amount_usd, discount_amount_usd, payment_method, country_code, promo_code, loyalty_points, source_vendor, source_currency, exchange_rate, vat_amount_usd, ingestionTime, source, _data_version

# COMMAND ----------

def normalize_vendor_b(df):
    # Ensure columns used below exist (defensive)
    required_cols = [
        ("order_date",      "string"),
        ("unit_price",      "string"),
        ("total_amount",    "string"),
        ("vat_amount",      "string"),
        ("product_code",    "string"),
        ("customer_email",  "string"),
        ("quantity",        "int"),
        ("country_code",    "string"),
        ("payment_method",  "string"),
    ]
    for c, t in required_cols:
        if c not in df.columns:
            df = df.withColumn(c, lit(None).cast(t))

    # Parse date: DD-MM-YYYY → timestamp
    df = df.withColumn(
        "order_timestamp",
        to_timestamp(col("order_date"), "dd-MM-yyyy")
    )

    # Add line number as default 1
    df = df.withColumn("line_number", lit(1))

    # Parse EUR amounts: €24,99 → 24.99
    def parse_eur_amount(col_name):
        return regexp_replace(
            regexp_replace(col(col_name), "€", ""),
            ",", "."
        ).cast("decimal(10,2)")

    df = df.withColumn("unit_price_eur",  parse_eur_amount("unit_price"))
    df = df.withColumn("total_amount_eur", parse_eur_amount("total_amount"))
    df = df.withColumn("vat_amount_eur",   parse_eur_amount("vat_amount"))

    # Convert EUR to USD (you can adjust rate as needed)
    EUR_TO_USD = 0.92
    df = df.withColumn(
        "unit_price_usd",
        (col("unit_price_eur") / EUR_TO_USD).cast("decimal(10,2)")
    )
    df = df.withColumn(
        "total_amount_usd",
        (col("total_amount_eur") / EUR_TO_USD).cast("decimal(10,2)")
    )
    df = df.withColumn(
        "vat_amount_usd",
        (col("vat_amount_eur") / EUR_TO_USD).cast("decimal(10,2)")
    )

    # Payment method standardization
    df = df.withColumn(
        "payment_method",
        when(col("payment_method") == "carte_bancaire", lit("bank_card"))
        .otherwise(col("payment_method"))
    )

    # Vendor B has no promotions
    df = df.withColumn("discount_amount_usd", lit(None).cast("decimal(10,2)"))
    df = df.withColumn("promo_code",          lit(None).cast("string"))
    df = df.withColumn("loyalty_points",      lit(None).cast("integer"))

    # Currency metadata
    df = df.withColumn("source_currency", lit("EUR"))
    df = df.withColumn("exchange_rate",  lit(EUR_TO_USD).cast("decimal(10,6)"))

    # Select canonical columns
    return df.select(
        col("order_id"),
        col("line_number"),
        col("order_timestamp"),
        col("customer_email"),
        col("product_code").alias("product_sku"),
        col("quantity").cast("integer"),
        col("unit_price_usd"),
        col("total_amount_usd"),
        col("discount_amount_usd"),
        col("payment_method"),
        col("country_code"),
        col("promo_code"),
        col("loyalty_points"),
        col("source").alias("source_vendor"),
        col("source_currency"),
        col("exchange_rate"),
        col("vat_amount_usd"),
        col("ingestionTime"),
        col("source")
    )



# COMMAND ----------

# MAGIC %md
# MAGIC ## Vendor C Data Processing
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC **1) Defines schemas for the three JSON string columns:**<br/>
# MAGIC     customer_info → customer struct (email, phone, country)<br/>
# MAGIC     line_items → items array of structs (sku, qty, price)<br/>
# MAGIC     payment_details → payment struct (method, currency, amount, status)<br/>
# MAGIC
# MAGIC **2) Cleans the JSON text (because it was CSV/TSV-escaped):**<br/>
# MAGIC     Removes outer quotes
# MAGIC     converts "" → "
# MAGIC     Creates customer_info_clean, line_items_clean, payment_details_clean.
# MAGIC
# MAGIC **3) Parses JSON into real structs/arrays using from_json.**<br/>
# MAGIC
# MAGIC **4) Ensures metadata columns exist:**<br/>
# MAGIC     source, ingestionTime, source, _data_version.
# MAGIC
# MAGIC **5) Flattens the nested JSON:**<br/>
# MAGIC     explode_outer(items) → one row per line item.<br/>
# MAGIC     Derives:<br/>
# MAGIC       order_id from order_number<br/>
# MAGIC       customer_email from customer.email<br/>
# MAGIC       country_code from customer.country<br/>
# MAGIC       product_sku, quantity, unit_price_local from item.*<br/>
# MAGIC       total_amount_local, payment_method, source_currency from payment.*<br/>
# MAGIC
# MAGIC **6) Parses timestamp:**<br/>
# MAGIC     created_at (ISO string) → order_timestamp.
# MAGIC
# MAGIC **7) Converts local currency → USD:**<br/>
# MAGIC     If JPY → divide by 150<br/>
# MAGIC     If KRW → divide by 1320<br/>
# MAGIC     Else → 1.0<br/>
# MAGIC     Computes unit_price_usd, total_amount_usd.<br/>
# MAGIC
# MAGIC **8) Fills promo/VAT fields with NULL (Vendor C has none):**<br/>
# MAGIC     discount_amount_usd, promo_code, loyalty_points, vat_amount_usd.
# MAGIC
# MAGIC **9) Returns a clean, canonical Silver schema with all standard columns for downstream use.**
# MAGIC

# COMMAND ----------

from pyspark.sql.types import StructType, StructField, StringType, IntegerType, ArrayType
from pyspark.sql.functions import (
    from_json, regexp_replace, explode_outer, col, to_timestamp, when, lit
)


def normalize_vendor_c(df):

    # 1) Define JSON schemas
    customer_schema = StructType([
        StructField("email",   StringType(), True),
        StructField("phone",   StringType(), True),
        StructField("country", StringType(), True),
    ])

    line_item_schema = StructType([
        StructField("sku",   StringType(),  True),
        StructField("qty",   IntegerType(), True),
        StructField("price", IntegerType(), True),
    ])

    payment_schema = StructType([
        StructField("method",   StringType(), True),
        StructField("currency", StringType(), True),
        StructField("amount",   IntegerType(), True),
        StructField("status",   StringType(), True),
    ])

    # 2) Parse JSON into structs/arrays
    df = (
        df
        .withColumn("customer", from_json(col("customer_info"), customer_schema))
        .withColumn("items",    from_json(col("line_items"), ArrayType(line_item_schema)))
        .withColumn("payment",  from_json(col("payment_details"), payment_schema))
    )

    # 3) Ensure metadata columns exist (if not present)
    for c, t in [
        ("source",       "string"),
        ("ingestionTime", "timestamp"),
        ("source",         "string")
    ]:
        if c not in df.columns:
            df = df.withColumn(c, lit(None).cast(t))

    # 4) Flatten JSON - explode items array (one row per line item)
    from pyspark.sql.window import Window
    from pyspark.sql.functions import row_number
    window_spec = Window.partitionBy("order_number").orderBy(lit(1))

    df = df.withColumn("item", explode_outer(col("items")))
    df = df.withColumn("line_number", row_number().over(window_spec))

    # 5) Extract nested fields
    df = df.withColumn("order_id",           col("order_number"))
    df = df.withColumn("customer_email",     col("customer.email"))
    df = df.withColumn("country_code",       col("customer.country"))
    df = df.withColumn("product_sku",        col("item.sku"))
    df = df.withColumn("quantity",           col("item.qty"))
    df = df.withColumn("unit_price_local",   col("item.price"))
    df = df.withColumn("total_amount_local", col("payment.amount"))
    df = df.withColumn("payment_method",     col("payment.method"))
    df = df.withColumn("source_currency",    col("payment.currency"))

    # 6) Parse ISO timestamp
    df = df.withColumn(
        "order_timestamp",
        to_timestamp(col("created_at"), "yyyy-MM-dd'T'HH:mm:ss'Z'")
    )

    # 7) Currency → USD
    df = df.withColumn(
        "exchange_rate",(
         when(col("source_currency") == "JPY", lit(150.0))
        .when(col("source_currency") == "KRW", lit(1320.0))
        .otherwise(lit(1.0))
        ).cast("decimal(10,6)")
    )

    df = df.withColumn(
        "unit_price_usd",
        (col("unit_price_local") / col("exchange_rate")).cast("decimal(10,2)")
    )
    df = df.withColumn(
        "total_amount_usd",
        (col("total_amount_local") / col("exchange_rate")).cast("decimal(10,2)")
    )

    # 8) No promos/VAT for Vendor C
    df = df.withColumn("discount_amount_usd", lit(None).cast("decimal(10,2)"))
    df = df.withColumn("promo_code",         lit(None).cast("string"))
    df = df.withColumn("loyalty_points",     lit(None).cast("integer"))
    df = df.withColumn("vat_amount_usd",     lit(None).cast("decimal(10,2)"))

    # 9) Final canonical select
    return df.select(
        col("order_id"),
        col("line_number"),
        col("order_timestamp"),
        col("customer_email"),
        col("product_sku"),
        col("quantity").cast("integer"),
        col("unit_price_usd"),
        col("total_amount_usd"),
        col("discount_amount_usd"),
        col("payment_method"),
        col("country_code"),
        col("promo_code"),
        col("loyalty_points"),
        col("source").alias("source_vendor"),
        col("source_currency"),
        col("exchange_rate"),
        col("vat_amount_usd"),
        col("ingestionTime"),
        col("source")
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Deduplication Strategy
# MAGIC
# MAGIC **What this code does (in simple words)**<br/>
# MAGIC <br/>
# MAGIC ```
# MAGIC deduplicate_orders(df)
# MAGIC   Treats any repeated order_id as potential duplicates.
# MAGIC   If payment_status column is missing → adds it with default "completed".
# MAGIC   Gives each row a priority:
# MAGIC     settled → 1 (best)
# MAGIC     completed → 2
# MAGIC     pending → 3
# MAGIC
# MAGIC   Inside each order_id:
# MAGIC     Orders rows by status priority (best first) and then by latest order_timestamp.
# MAGIC     Marks the best row as _is_duplicate = False and all others as _is_duplicate = True.
# MAGIC     Adds _duplicate_reason text only for rows marked as duplicates.
# MAGIC
# MAGIC   Drops helper columns and returns the DataFrame with:
# MAGIC     _is_duplicate (True/False)
# MAGIC     _duplicate_reason
# MAGIC
# MAGIC   get_deduplicated_silver(df)
# MAGIC     Keeps only non-duplicate rows (_is_duplicate = False) → for Silver table.
# MAGIC
# MAGIC ```

# COMMAND ----------

from pyspark.sql.window import Window
from pyspark.sql.functions import col, when, lit, row_number, count

def deduplicate_orders(df):
    """
    Deduplicate orders using business rules.

    Priority Rules:
    1. Status: SETTLED > COMPLETED > PENDING
    2. If same status: Keep latest timestamp

    Tracking:
    - Mark duplicates with _is_duplicate flag
    - Record reason in _duplicate_reason
    - Keep all records in Bronze, remove only in Silver
    """

    # Ensure payment_status exists (Vendor A/B may not have it)
    if "payment_status" not in df.columns:
        df = df.withColumn("payment_status", lit("completed"))

    df = df.withColumn(
        "_status_priority",
        when(col("payment_status") == "settled",   lit(1))
        .when(col("payment_status") == "completed", lit(2))
        .when(col("payment_status") == "pending",   lit(3))
        .otherwise(lit(2))
    )

    window_spec = (
        Window.partitionBy("order_id","line_number")
              .orderBy(col("_status_priority").asc(),
                       col("order_timestamp").desc())
    )

    df = df.withColumn("_row_rank", row_number().over(window_spec))

    window_count = Window.partitionBy("order_id", "line_number")
    df = df.withColumn("_duplicate_count", count("*").over(window_count))

    df = df.withColumn("_is_duplicate", col("_row_rank") > 1)

    df = df.withColumn(
        "_duplicate_reason",
        when(col("_is_duplicate") & (col("_duplicate_count") > 1),
             lit("Duplicate order - lower status priority or older timestamp"))
        .otherwise(lit(None))
    )

    return df.drop("_status_priority", "_row_rank", "_duplicate_count")


def get_deduplicated_silver(df):
    """Return only non-duplicate records for Silver layer."""
    return df.filter(col("_is_duplicate") == False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Preparing Siler Layer

# COMMAND ----------

# Read Bronze Delta tables
df_a_bronze = spark.table("bronze.vendor_a_shopify")
df_b_bronze = spark.table("bronze.magentoexport")
df_c_bronze = spark.table("bronze.customplatform")


# Normalize each vendor
df_a_norm = normalize_vendor_a(df_a_bronze)
df_b_norm = normalize_vendor_b(df_b_bronze)
df_c_norm = normalize_vendor_c(df_c_bronze)

# Union all into unified DF
df_unified = (
    df_a_norm
      .unionByName(df_b_norm)
      .unionByName(df_c_norm)
)

print("Unified rows:", df_unified.count())

df_all = deduplicate_orders(df_unified)

# How many are duplicates vs not
df_all.groupBy("_is_duplicate").count().show()

# display(get_deduplicated_silver(df_all))
df_silver = get_deduplicated_silver(df_all)
target_table = "silver.orders_silver_unified"


(
    df_silver.write
        .format("delta")
        .mode("overwrite")
        .saveAsTable(target_table)
)


# COMMAND ----------

display(
  df_silver
  .dropDuplicates(["quantity"])
)

# COMMAND ----------



