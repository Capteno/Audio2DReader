#pragma once

#include "app.h"

struct ImFont;
extern ImFont* titleFont;

void applyTheme();
void handleKeys(App& app);
void drawWindow(App& app);
