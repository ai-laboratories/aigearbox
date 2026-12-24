    .section .rodata
    .balign 64
    .global ag_noise_fatbin
ag_noise_fatbin:
    .incbin "noise_torch.fatbin"
    .global ag_noise_fatbin_end
ag_noise_fatbin_end:
    .byte 0
    .section .note.GNU-stack,"",@progbits
