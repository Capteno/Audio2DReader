#include "interface.h"

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#define NOMINMAX
#include <windows.h>
#include <dwmapi.h>
#pragma comment(lib, "dwmapi.lib")
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>

int wmain(int argc, wchar_t** argv) {  // wide, to take any file name
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_TRUE);
    GLFWwindow* window = glfwCreateWindow(1280, 800, "Audio2DReader", nullptr, nullptr);
    if (!window) return 1;
    const BOOL dark = TRUE;
    DwmSetWindowAttribute(glfwGetWin32Window(window), DWMWA_USE_IMMERSIVE_DARK_MODE, &dark, sizeof dark);
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    float scale = 1;
    glfwGetWindowContentScale(window, &scale, nullptr);
    applyTheme();
    ImGui::GetStyle().ScaleAllSizes(scale);
    ImGui::GetStyle().FontScaleDpi = scale;
    ImFontAtlas& fonts = *ImGui::GetIO().Fonts;
    if (std::filesystem::exists("C:/Windows/Fonts/segoeui.ttf")) fonts.AddFontFromFileTTF("C:/Windows/Fonts/segoeui.ttf", 17);
    if (std::filesystem::exists("C:/Windows/Fonts/seguisb.ttf")) titleFont = fonts.AddFontFromFileTTF("C:/Windows/Fonts/seguisb.ttf", 17);

    {
        App app;
        glfwSetWindowUserPointer(window, &app);
        glfwSetDropCallback(window, [](GLFWwindow* target, int, const char** paths) {
            App& app = *static_cast<App*>(glfwGetWindowUserPointer(target));
            app.openAny(reinterpret_cast<const char8_t*>(paths[0]));
        });
        ImGui_ImplGlfw_InitForOpenGL(window, true);
        ImGui_ImplOpenGL3_Init();
        if (argc > 1) app.openAny(argv[1]);

        double last = glfwGetTime();
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            const double now = glfwGetTime(), elapsed = std::min(now - last, 0.1);  // no jump after a blocked turn
            if (app.tab == kDraw) app.updateDrawing();
            if (app.tab == kFilm) app.studio.update(elapsed);
            if (app.tab == kListen) app.update(elapsed);
            app.speaker.alive = last = now;

            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            handleKeys(app);
            // ImGui types into a slider on Ctrl+click: a double click does the same.
            bool& ctrl = ImGui::GetIO().KeyCtrl;
            const bool held = ctrl;
            ctrl |= ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);
            drawWindow(app);
            ctrl = held;
            ImGui::Render();
            int width, height;
            glfwGetFramebufferSize(window, &width, &height);
            glViewport(0, 0, width, height);
            glClear(GL_COLOR_BUFFER_BIT);
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            glfwSwapBuffers(window);
        }
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwTerminate();
}
