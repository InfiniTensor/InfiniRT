#pragma once

constexpr int RTLD_NOW = 2;
constexpr int RTLD_LOCAL = 0;

#define dlopen MockOpen
#define dlsym MockSymbol

void* MockOpen(const char*, int);

void* MockSymbol(void*, const char*);
