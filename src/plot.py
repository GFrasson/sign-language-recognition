from os import path
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from matplotlib import pyplot as plt
from file_utils import make_directories

# Dicionário de tradução das classes
TRANSLATIONS = {
    "Professor": "Teacher",
    "Estudar": "To study",
    "Aluno": "Student",
    "Dúvida": "Doubt",
    "Perguntar": "To ask",
    "Responder": "To answer",
    "Entender": "To understand",
    "Pesquisar": "To research",
    "Aprender": "To learn",
    "Quadro": "Board",
    "Prova": "Exam",
    "Trabalho": "School Assignment",
    "Computador": "Computer",
    "Internet": "Internet",
    "Tecnologia": "Technology",
    "Algoritmo": "Algorithm",
    "Inteligência Artificial": "Artificial Intelligence",
    "Software": "Software",
    "Código": "Source code",
    "Compilador": "Compiler"
}


def plot_confusion_matrix_english(y_test, y_pred, unique_labels, title: str, models_folder: str, target_names: list[str] = None):
    matrix = confusion_matrix(y_test, y_pred, labels=unique_labels, normalize='true')

    # Define os rótulos originais e aplica a tradução em inglês usando o dicionário
    original_labels = target_names if target_names is not None else unique_labels
    display_labels = [TRANSLATIONS.get(label, label) for label in original_labels]
    
    fig, ax = plt.subplots(figsize=(12, 12))
    disp = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=display_labels)
    
    # O values_format='.1%' nativamente usa pontos (ex: 80.0%)
    disp.plot(cmap=plt.cm.Blues, ax=ax, xticks_rotation='vertical', values_format='.1%', colorbar=False, text_kw={'fontsize': 9})

    ax.tick_params(axis='both', which='major', labelsize=18)
    
    # Textos dos eixos atualizados
    ax.set_xlabel('Predicted label', fontsize=16)
    ax.set_ylabel('True label', fontsize=16)

    plt.tight_layout()
    # Nome de saída alterado para não sobrescrever a versão em português
    plt.savefig(path.join(models_folder, "confusion_matrix_en.svg"), bbox_inches='tight')
    plt.close('all')


def plot_confusion_matrix(y_test, y_pred, unique_labels, title: str, models_folder: str, target_names: list[str] = None):
    matrix = confusion_matrix(y_test, y_pred, labels=unique_labels, normalize='true')

    display_labels = target_names if target_names is not None else unique_labels
    
    fig, ax = plt.subplots(figsize=(12, 12))
    disp = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=display_labels)
    disp.plot(cmap=plt.cm.Blues, ax=ax, xticks_rotation='vertical', values_format='.1%', colorbar=False, text_kw={'fontsize': 9})
    # disp.plot(cmap=plt.cm.Blues, ax=ax, xticks_rotation='vertical', values_format='.1%', colorbar=False, text_kw={'fontsize': 24})

    for text in disp.text_.ravel():
        text.set_text(text.get_text().replace('.', ','))
    
    # Especialistas
    # ax.tick_params(axis='both', which='major', labelsize=24)
    # ax.set_xlabel('Rótulo previsto', fontsize=24)
    # ax.set_ylabel('Rótulo verdadeiro', fontsize=24)
    
    ax.tick_params(axis='both', which='major', labelsize=18)
    ax.set_xlabel('Rótulo previsto', fontsize=16)
    ax.set_ylabel('Rótulo verdadeiro', fontsize=16)

    plt.tight_layout()
    plt.savefig(path.join(models_folder, "confusion_matrix.svg"), bbox_inches='tight')
    plt.close('all')


def plot_training_history(history, folder="models"):
    """Gera e salva gráficos de acurácia e perda."""
    make_directories(folder)
    accuracy_file_path = path.join(folder, "accuracy.svg")
    loss_file_path = path.join(folder, "loss.svg")

    plt.plot(history.history['accuracy'], label='Acurácia')
    plt.plot(history.history['val_accuracy'], label='Acurácia de Validação')
    plt.legend()
    plt.savefig(accuracy_file_path)
    plt.close('all')

    plt.plot(history.history['loss'], label='Perda')
    plt.plot(history.history['val_loss'], label='Perda de Validação')
    plt.legend()
    plt.savefig(loss_file_path)
    plt.close('all')
