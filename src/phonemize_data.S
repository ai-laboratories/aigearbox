    .section .rodata
    .balign 16
    .global ag_misaki_gold
ag_misaki_gold:
    .incbin "misaki/us_gold.json"
    .global ag_misaki_gold_end
ag_misaki_gold_end:
    .byte 0
    .balign 16
    .global ag_misaki_silver
ag_misaki_silver:
    .incbin "misaki/us_silver.json"
    .global ag_misaki_silver_end
ag_misaki_silver_end:
    .byte 0
    .balign 16
    .global ag_spacy_exceptions
ag_spacy_exceptions:
    .incbin "spacy_en/tokenizer_exceptions.json"
    .global ag_spacy_exceptions_end
ag_spacy_exceptions_end:
    .byte 0
    .balign 16
    .global ag_g2p_model
ag_g2p_model:
    .incbin "g2p_en_us/model.safetensors"
    .global ag_g2p_model_end
ag_g2p_model_end:
    .byte 0
    .section .note.GNU-stack,"",@progbits
