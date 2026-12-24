#ifndef AIGEARBOX_TOOLS_CLI_HELP_H
#define AIGEARBOX_TOOLS_CLI_HELP_H
#include <stdio.h>
void ag_cli_help_list(FILE *f);
int ag_cli_help(int argc, char **argv);
int ag_cli_about(int argc, char **argv);
int ag_cli_menu(void);
#endif
