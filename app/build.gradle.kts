import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "app.planer"
    compileSdk = 35
    defaultConfig {
        applicationId = "app.planer"
        minSdk = 29 // MediaStore.Downloads
        targetSdk = 35
        versionCode = 8
        versionName = "1.7"
        ndk { abiFilters += listOf("arm64-v8a", "x86_64") } // Handys + Emulator
        externalNativeBuild {
            // Sprach-Engine immer optimiert bauen, im Debug-Build wäre sie um ein Vielfaches langsamer
            // c++_shared: die Engine besteht auf arm64 aus mehreren Bibliotheken, die sich eine C++-Laufzeit teilen müssen
            cmake { arguments += listOf("-DCMAKE_BUILD_TYPE=Release", "-DANDROID_STL=c++_shared") }
        }
    }
    ndkVersion = "30.0.16248370"
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
            // ggml object paths are deep; inside a long project path ninja hits Windows MAX_PATH (260)
            buildStagingDirectory = file("${System.getProperty("user.home")}/.planer-cxx")
        }
    }
    // Updates nimmt Android nur mit demselben Schlüssel an, deshalb nicht der Debug-Schlüssel des PCs: Den teilen sich alle Projekte.
    // Die Gradle-Eigenschaft tellday.keystore nennt die Datei mit den Angaben dazu. Fehlt sie, entsteht keine APK, die Tests laufen trotzdem.
    signingConfigs {
        create("tellday") {
            val f = providers.gradleProperty("tellday.keystore").orNull?.let { file(it) }
            if (f?.isFile == true) {
                val p = Properties().apply { f.inputStream().use { load(it) } }
                storeFile = f.resolveSibling(p.getValue("storeFile") as String)
                storePassword = p.getValue("storePassword") as String
                keyAlias = p.getValue("keyAlias") as String
                keyPassword = p.getValue("keyPassword") as String
            }
        }
    }
    buildTypes {
        debug { signingConfig = signingConfigs.getByName("tellday") } // lässt sich so über die Release-Version installieren
        release {
            signingConfig = signingConfigs.getByName("tellday")
            // Ungenutzten Bibliothekscode weglassen: macht zwei Drittel der APK aus
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"))
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures { compose = true }
    testOptions.unitTests {
        isIncludeAndroidResources = true // Oberfläche und Widget im Test
        all {
            it.systemProperty("java.io.tmpdir", it.temporaryDir.path) // Testdateien nach build/ statt in den Temp-Ordner des PCs
            it.setForkEvery(1) // Compose behält Zustand je JVM: Jede Testklasse mit Oberfläche braucht ihre eigene
        }
    }
    packaging { jniLibs.useLegacyPackaging = true } // Bibliotheken entpacken: ggml sucht seine CPU-Varianten in einem Ordner
}

// Ohne Schlüssel baute Gradle stillschweigend eine unsignierte APK. Vor dem ersten Task prüfen: Die Sprach-Engine zu kompilieren dauert Minuten
gradle.taskGraph.whenReady {
    val key = android.signingConfigs.getByName("tellday").storeFile
    if (key?.isFile != true && allTasks.any { it.project == project && it.name in listOf("packageDebug", "packageRelease") })
        throw GradleException("Signaturschlüssel fehlt (${key ?: "tellday.keystore in ~/.gradle/gradle.properties zeigt auf keine Datei"}), siehe docs/ARCHITEKTUR.md, Abschnitt Build")
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2024.12.01"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-core")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("com.journeyapps:zxing-android-embedded:4.3.0") // Strichcodes lesen, auf dem Handy und ohne Google-Dienste
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.14.1") // echtes SQLite und org.json im JVM-Test
}
