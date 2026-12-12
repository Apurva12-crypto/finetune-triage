# Confusion analysis: LoRA Qwen2.5-0.5B, n_train 10003, seed 0 rerun
accuracy 0.9282 on 3080 queries (40 per intent), 221 errors

## Top 15 confused pairs (gold -> predicted)
| gold | predicted | count |
|---|---|---|
| transfer_timing | balance_not_updated_after_bank_transfer | 8 |
| card_payment_not_recognised | compromised_card | 6 |
| top_up_failed | pending_top_up | 6 |
| get_disposable_virtual_card | getting_virtual_card | 5 |
| card_payment_not_recognised | direct_debit_payment_not_recognised | 4 |
| fiat_currency_support | exchange_via_app | 4 |
| transfer_not_received_by_recipient | balance_not_updated_after_bank_transfer | 4 |
| receiving_money | exchange_via_app | 3 |
| topping_up_by_card | pending_top_up | 3 |
| top_up_reverted | pending_top_up | 3 |
| pending_transfer | balance_not_updated_after_bank_transfer | 3 |
| card_delivery_estimate | card_arrival | 3 |
| transfer_fee_charged | card_payment_fee_charged | 3 |
| balance_not_updated_after_bank_transfer | pending_transfer | 3 |
| card_arrival | card_delivery_estimate | 3 |

## 10 weakest classes
| class | error rate | errors/total |
|---|---|---|
| card_payment_not_recognised | 0.28 | 11/40 |
| transfer_timing | 0.25 | 10/40 |
| transfer_not_received_by_recipient | 0.23 | 9/40 |
| declined_transfer | 0.23 | 9/40 |
| top_up_reverted | 0.20 | 8/40 |
| top_up_failed | 0.20 | 8/40 |
| topping_up_by_card | 0.17 | 7/40 |
| get_disposable_virtual_card | 0.17 | 7/40 |
| card_acceptance | 0.15 | 6/40 |
| fiat_currency_support | 0.15 | 6/40 |
